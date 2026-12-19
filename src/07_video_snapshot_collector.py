from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi
INPUT = ROOT / "data" / "processed" / "youtube_dataset_model_ready.csv"
OUTPUT = ROOT / "data" / "processed" / "video_statistics_history.csv"
FIELDS = ["video_id", "measured_at", "view_count", "like_count", "comment_count", "status", "source", "run_id"]
ENDPOINT = "https://www.googleapis.com/youtube/v3/videos"


def arguments():
    p = argparse.ArgumentParser(description="YouTube video istatistiklerini tarihli kaydet")
    p.add_argument("--input", type=Path, default=INPUT)
    p.add_argument("--output", type=Path, default=OUTPUT)
    # API anahtari komut satirindan alinmaz (shell gecmisi / surec listesi sizintisi). Yalnizca YOUTUBE_API_KEY.
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--pause", type=float, default=0.2)
    p.add_argument("--seed-baseline", action="store_true", help="CSV'deki tarihli ilk ölçümleri geçmişe ekle; API çağrısı yapmaz")
    p.add_argument("--dry-run", action="store_true", help="API çağrısı veya yazma yapma")
    return p.parse_args()


def valid_ids(path):
    require_usable(path, 'derived')
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"video_id"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Giriş CSV'sinde video_id sütunu yok")
        rows = list(reader)
    ids = list(dict.fromkeys((r.get("video_id") or "").strip() for r in rows))
    return [x for x in ids if x], rows


def existing_keys(path):
    require_usable(path, 'derived')
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"video_id", "measured_at"}.issubset(reader.fieldnames or []):
            raise ValueError("Geçmiş CSV sütunları beklenenden farklı")
        return {(r["video_id"], r["measured_at"]) for r in reader}


def append_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    has_header = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not has_header:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())


def count(value):
    if value is None or str(value).strip() == "":
        return ""
    try:
        number = float(value)
        if number < 0 or not number.is_integer():
            return ""
        return str(int(number))
    except (TypeError, ValueError, OverflowError):
        return ""


def baseline(ids, rows, out, dry_run):
    known = existing_keys(out)
    accepted = set(ids)
    inserts = []
    for row in rows:
        vid = (row.get("video_id") or "").strip()
        raw_date = (row.get("collected_at") or "").strip()
        views = count(row.get("view_count"))
        if not vid or vid not in accepted or not raw_date or not views:
            continue
        try:
            dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                continue
            stamp = dt.astimezone(timezone.utc).isoformat(timespec="microseconds")
        except ValueError:
            continue
        if (vid, stamp) in known:
            continue
        inserts.append({"video_id": vid, "measured_at": stamp, "view_count": views,
                        "like_count": count(row.get("like_count")),
                        "comment_count": count(row.get("comment_count")),
                        "status": "ok", "source": "initial_dataset", "run_id": "baseline"})
        known.add((vid, stamp))
    if not dry_run and inserts:
        append_rows(out, inserts)
    print(f"İlk ölçüm kaydı: {len(inserts)} {'aday' if dry_run else 'eklendi'}")


def fetch_batch(ids, key, attempts=4):
    query = urlencode({"part": "statistics", "id": ",".join(ids), "key": key,
                       "fields": "items(id,statistics(viewCount,likeCount,commentCount))"})
    url = f"{ENDPOINT}?{query}"
    for attempt in range(attempts):
        try:
            with urlopen(url, timeout=30) as response:
                return json.load(response).get("items", [])
        except HTTPError as error:
            detail = error.read(600).decode("utf-8", errors="replace")
            if error.code in {429, 500, 502, 503, 504} and attempt < attempts - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"YouTube API HTTP {error.code}: {detail}") from None
        except (URLError, TimeoutError) as error:
            if attempt < attempts - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"Bağlantı hatası: {type(error).__name__}") from None
    raise RuntimeError("API isteği tamamlanamadı")


def main():
    args = arguments()
    if not 1 <= args.batch_size <= 50:
        raise ValueError("batch-size 1–50 aralığında olmalı")
    ids, rows = valid_ids(args.input)
    print(f"Benzersiz video: {len(ids)}")
    if args.seed_baseline:
        baseline(ids, rows, args.output, args.dry_run)
        return
    total_batches = (len(ids) + args.batch_size - 1) // args.batch_size
    print(f"Batch sayısı: {total_batches}; çıktı: {args.output}")
    if args.dry_run:
        print("Dry-run: API çağrısı yapılmadı, dosya yazılmadı")
        return
    key = os.getenv("YOUTUBE_API_KEY", "").strip()
    if not key:
        raise ValueError("YOUTUBE_API_KEY ortam değişkeni tanımlanmamış")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    ok = missing = 0
    for start in range(0, len(ids), args.batch_size):
        chunk = ids[start:start + args.batch_size]
        items = fetch_batch(chunk, key)
        measured_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        by_id = {item["id"]: item.get("statistics", {}) for item in items if "id" in item}
        result = []
        for vid in chunk:
            statistics = by_id.get(vid)
            available = statistics is not None and count(statistics.get("viewCount")) != ""
            result.append({"video_id": vid, "measured_at": measured_at,
                           "view_count": count(statistics.get("viewCount")) if available else "",
                           "like_count": count(statistics.get("likeCount")) if available else "",
                           "comment_count": count(statistics.get("commentCount")) if available else "",
                           "status": "ok" if available else "unavailable",
                           "source": "youtube_data_api_v3", "run_id": run_id})
            ok += int(available)
            missing += int(not available)
        append_rows(args.output, result)
        n = start // args.batch_size + 1
        print(f"Batch {n}/{total_batches} kaydedildi ({len(result)} video)")
        if start + args.batch_size < len(ids):
            time.sleep(max(args.pause, 0))
    print(f"Tamamlandı | ok={ok} | unavailable={missing} | run_id={run_id}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        sys.exit(1)
