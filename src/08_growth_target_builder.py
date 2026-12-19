from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi
DEFAULT_HISTORY = ROOT / 'data' / 'processed' / 'video_statistics_history.csv'
DEFAULT_OUTPUT = ROOT / 'outputs' / 'growth_targets'


def timestamp(value):
    dt = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError('Timezone bulunamadi')
    return dt.astimezone(timezone.utc)


def nonnegative_int(value):
    if value is None or str(value).strip() == '':
        return None
    num = float(value)
    if not math.isfinite(num) or num < 0 or not num.is_integer():
        return None
    return int(num)


def load_history(path):
    require_usable(path, 'derived')
    if not path.exists():
        raise FileNotFoundError(f'Gecmis dosyasi bulunamadi: {path}. Once 07_video_snapshot_collector.py calistirin.')
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'video_id', 'measured_at', 'view_count', 'status'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Eksik sutunlar: ' + ', '.join(sorted(required - set(reader.fieldnames or []))))
        rows = list(reader)
    grouped = defaultdict(list)
    invalid = Counter()
    seen = set()
    for row in rows:
        vid = (row.get('video_id') or '').strip()
        if not vid or (row.get('status') or '').strip().lower() != 'ok':
            invalid['empty_id_or_not_ok'] += 1
            continue
        try:
            dt = timestamp(row.get('measured_at') or '')
            views = nonnegative_int(row.get('view_count'))
        except (ValueError, OverflowError):
            invalid['invalid_timestamp_or_count'] += 1
            continue
        if views is None:
            invalid['invalid_timestamp_or_count'] += 1
            continue
        key = (vid, dt)
        if key in seen:
            invalid['duplicate_timestamp'] += 1
            continue
        seen.add(key)
        grouped[vid].append({'dt': dt, 'views': views, 'source': row.get('source', ''), 'run_id': row.get('run_id', '')})
    for group in grouped.values():
        group.sort(key=lambda r: r['dt'])
    return grouped, len(rows), invalid


def build_pairs(grouped, days, tolerance_hours):
    target_hours = days * 24
    eligible = []
    reasons = Counter()
    for vid, snapshots in grouped.items():
        if len(snapshots) < 2:
            reasons['only_one_measurement'] += 1
            continue
        candidate_pairs = []
        for i, start in enumerate(snapshots[:-1]):
            for end in snapshots[i+1:]:
                elapsed = (end['dt'] - start['dt']).total_seconds() / 3600
                error = abs(elapsed - target_hours)
                if error <= tolerance_hours:
                    candidate_pairs.append((error, start['dt'], start, end, elapsed))
        if not candidate_pairs:
            reasons['no_interval_in_window'] += 1
            continue
        # Bir video icin en uygun tek cift; esitte en erken baslayan secilir.
        _, _, start, end, elapsed = min(candidate_pairs, key=lambda x: (x[0], x[1]))
        growth = end['views'] - start['views']
        if growth < 0:
            reasons['negative_growth_excluded'] += 1
            continue
        eligible.append({
            'video_id': vid,
            'start_measured_at': start['dt'].isoformat(),
            'end_measured_at': end['dt'].isoformat(),
            'interval_hours': round(elapsed, 4),
            'start_view_count': start['views'],
            'end_view_count': end['views'],
            'views_growth': growth,
            'log1p_views_growth': round(math.log1p(growth), 10),
            'start_source': start['source'],
            'end_source': end['source'],
            'start_run_id': start['run_id'],
            'end_run_id': end['run_id'],
        })
        reasons['eligible'] += 1
    return eligible, reasons


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description='Gercek zaman araligina dayali YouTube buyume hedefi')
    parser.add_argument('--history', type=Path, default=DEFAULT_HISTORY)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--days', type=int, default=7)
    parser.add_argument('--tolerance-hours', type=float, default=12.0)
    args = parser.parse_args()
    if args.days < 1 or not 0 <= args.tolerance_hours < args.days * 24:
        parser.error('days >= 1 ve 0 <= tolerance-hours < days*24 olmali')
    grouped, total, invalid = load_history(args.history)
    rows, counts = build_pairs(grouped, args.days, args.tolerance_hours)
    output_name = f'growth_{args.days}d.csv'
    fields = ['video_id', 'start_measured_at', 'end_measured_at', 'interval_hours',
              'start_view_count', 'end_view_count', 'views_growth', 'log1p_views_growth',
              'start_source', 'end_source', 'start_run_id', 'end_run_id']
    write_csv(args.output_dir / output_name, rows, fields)
    report = {
        'history_rows': total,
        'valid_unique_video_count': len(grouped),
        'videos_with_multiple_snapshots': sum(len(v) >= 2 for v in grouped.values()),
        'requested_days': args.days,
        'tolerance_hours': args.tolerance_hours,
        'accepted_interval_hours': [args.days * 24 - args.tolerance_hours, args.days * 24 + args.tolerance_hours],
        'eligible_video_count': len(rows),
        'exclusion_reasons_by_video': dict(counts),
        'invalid_history_rows': dict(invalid),
        'note': 'Bu hedef, iki olcum arasindaki buyumedir; yayindan sonraki ilk N gun performansi degildir. Her video icin tek en yakin olcum cifti secilir. Gelecek olcum hedef olarak kullanilir; tahmin girdisi olarak kullanilmamalidir.'
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'growth_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Gecmis satiri: {total} | benzersiz gecerli video: {len(grouped)}')
    print(f'Birden fazla olcumu olan video: {report["videos_with_multiple_snapshots"]}')
    print(f'{args.days} gun hedefi (+/- {args.tolerance_hours:g} saat): {len(rows)} uygun video')
    print('Haric tutma nedenleri:', dict(counts))
    print('Cikti:', args.output_dir / output_name)
    print('Rapor:', args.output_dir / 'growth_report.json')


if __name__ == '__main__':
    main()
