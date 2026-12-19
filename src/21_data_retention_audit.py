"""Read-only retention audit of legacy (pre-collector) YouTube API data and derived files.

Never deletes or modifies anything. Reports, per file:
  * whether it carries API fetch timestamps (collected_at / snapshot_at / measured_at ...),
  * the oldest/newest fetch time and age in days,
  * status under the strict 30-day rule (refreshing later does NOT legalise the old values),
  * whether it looks like raw API data (stat/metadata columns) or a derived artefact,
  * backups/archives that contain such files.
Output contains only paths, counts and dates (no API values).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FETCH_COLUMNS = ('collected_at', 'snapshot_at', 'old_collected_at', 'measured_at', 'fetched_at', 'retrieved_at')
STAT_COLUMNS = ('view_count', 'like_count', 'comment_count', 'current_view_count', 'old_view_count',
                'channel_subscriber_count', 'subscriber_count', 'views', 'view_delta', 'view_delta_per_day')
META_COLUMNS = ('title', 'description', 'tags', 'channel_title')
SCAN_DIRS = ('data', 'outputs')
SKIP_PARTS = {'prospective'}  # managed by 20_prospective_collector.py (own purge)
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def parse(value):
    try:
        dt = datetime.fromisoformat(str(value).strip().replace('Z', '+00:00'))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def audit_csv(path, now, limit_days, root=ROOT):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        fetch_cols = [c for c in header if c in FETCH_COLUMNS]
        oldest = newest = None
        rows = 0
        ids = set()
        for row in reader:
            rows += 1
            if row.get('video_id'):
                ids.add(row['video_id'])
            for col in fetch_cols:
                ts = parse(row.get(col, ''))
                if ts:
                    oldest = ts if oldest is None or ts < oldest else oldest
                    newest = ts if newest is None or ts > newest else newest
    stats = [c for c in header if c in STAT_COLUMNS]
    meta = [c for c in header if c in META_COLUMNS]
    kind = 'raw_or_joined_api_data' if fetch_cols and (stats or meta) else (
        'api_fields_without_fetch_time' if stats or meta else 'derived_aggregate_or_model_output')
    if oldest is not None:
        age = (now - oldest).days
        status = 'expired_strict_30d' if age > limit_days else 'within_30d'
    else:
        age, status = None, 'unknown_fetch_time_assume_legacy_derived'
    return {'path': str(path.relative_to(root)), 'rows': rows, 'distinct_video_ids': len(ids), 'kind': kind,
            'fetch_columns': fetch_cols, 'stat_columns': stats, 'metadata_columns': meta,
            'oldest_fetch': oldest.isoformat() if oldest else None,
            'newest_fetch': newest.isoformat() if newest else None,
            'oldest_fetch_age_days': age, 'status': status}


def audit_archive(path, root=ROOT):
    names = []
    try:
        if tarfile.is_tarfile(path):
            with tarfile.open(path) as archive:
                names = archive.getnames()
        elif zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
    except (OSError, tarfile.TarError, zipfile.BadZipFile) as exc:
        return {'path': str(path.relative_to(root)), 'error': type(exc).__name__}
    hits = [n for n in names if n.endswith('.csv') and any(f'{d}/' in n for d in SCAN_DIRS)]
    return {'path': str(path.relative_to(root)), 'contains_data_csv': len(hits),
            'status': 'backup_contains_legacy_api_data' if hits else 'no_data_csv',
            'modified': datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()}


def audit(root=ROOT, now=None, limit_days=30):
    now = now or datetime.now(timezone.utc)
    files = []
    for top in SCAN_DIRS:
        base = root / top
        if base.is_dir():
            for path in sorted(base.rglob('*.csv')):
                if SKIP_PARTS.intersection(path.relative_to(root).parts):
                    continue
                files.append(audit_csv(path, now, limit_days, root))
    archives = []
    for pattern in ('_backups/*.tar.gz', '_backups/*.tgz', '_backups/*.zip', '*.zip'):
        archives.extend(audit_archive(p, root) for p in sorted(root.glob(pattern)))
    summary = {}
    for item in files:
        summary[item['status']] = summary.get(item['status'], 0) + 1
    return {'audited_at': now.isoformat(), 'rule': f'strict_{limit_days}d', 'read_only': True,
            'summary': summary, 'files': files, 'archives': archives,
            'note': 'Rapor yalnizca bilgi amaclidir; hicbir dosya silinmedi veya degistirilmedi.'}


def main():
    parser = argparse.ArgumentParser(description='Eski YouTube API verisi saklama denetimi (salt okunur)')
    parser.add_argument('--write', type=Path, help='JSON raporu bu yola yaz (ornek: outputs/compliance/legacy_audit.json)')
    args = parser.parse_args()
    report = audit()
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.write:
        target = args.write if args.write.is_absolute() else ROOT / args.write
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8')
        print('Rapor:', target)
    else:
        print(text)


if __name__ == '__main__':
    main()
