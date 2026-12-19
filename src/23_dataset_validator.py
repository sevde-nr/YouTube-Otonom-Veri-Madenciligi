"""Schema and quality validation for 21-column YouTube datasets (legacy schema / refresh output).

Purpose 'quality_check' only: reports counts (rows, missing values, duplicates, duration bands ...),
never fills missing values and never writes API values. Missing like/comment counts stay missing
(hidden by the owner or not returned), they are NOT zero.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_sources import require_usable  # noqa: E402

SCHEMA_21 = ['video_id', 'title', 'description', 'tags', 'category_id', 'channel_id', 'channel_title',
             'channel_subscriber_count', 'channel_video_count', 'channel_total_view_count', 'published_at',
             'duration', 'view_count', 'like_count', 'comment_count', 'topic', 'search_query', 'search_language',
             'search_order', 'video_duration_filter', 'collected_at']
COUNT_COLS = ['view_count', 'like_count', 'comment_count', 'channel_subscriber_count', 'channel_video_count',
              'channel_total_view_count']


def iso_seconds(value):
    match = re.fullmatch(r'P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?', str(value or ''))
    if not match or not any(g is not None for g in match.groups()):
        return None
    d, h, m, s = (int(x or 0) for x in match.groups())
    return d * 86400 + h * 3600 + m * 60 + s


def validate(path, reference_ids=None):
    require_usable(path, 'quality_check')
    df = pd.read_csv(path, dtype={'video_id': str, 'channel_id': str, 'category_id': str})
    issues = []
    schema_ok = list(df.columns) == SCHEMA_21
    if not schema_ok:
        issues.append(f'schema_mismatch: eksik={sorted(set(SCHEMA_21) - set(df.columns))} fazla={sorted(set(df.columns) - set(SCHEMA_21))}')
    ids = df['video_id'].astype('string').str.strip()
    seconds = df['duration'].map(iso_seconds)
    collected = pd.to_datetime(df['collected_at'], utc=True, errors='coerce')
    published = pd.to_datetime(df['published_at'], utc=True, errors='coerce')
    counts = {c: pd.to_numeric(df[c], errors='coerce') for c in COUNT_COLS if c in df}
    report = {
        'file': Path(path).name, 'rows': int(len(df)), 'columns': int(df.shape[1]), 'schema_21_exact_order': schema_ok,
        'empty_video_id': int(ids.isna().sum() + (ids == '').sum()), 'duplicate_video_id': int(ids.duplicated().sum()),
        'distinct_channels': int(df['channel_id'].nunique()), 'topics': df['topic'].value_counts().to_dict(),
        'distinct_queries': int(df['search_query'].nunique()),
        'search_order_values': sorted(df['search_order'].dropna().unique().tolist()),
        'missing_values': {c: int(v) for c, v in df.isna().sum().items() if v},
        'missing_is_not_zero': 'Eksik like/comment/view degerleri sifirla doldurulmadi.',
        'zero_counts': {c: int((v == 0).sum()) for c, v in counts.items()},
        'negative_counts': {c: int((v < 0).sum()) for c, v in counts.items() if (v < 0).any()},
        'duration_parse_failed': int(seconds.isna().sum()),
        'duration_bands_seconds': {'<=60': int((seconds <= 60).sum()), '61-180': int(((seconds > 60) & (seconds <= 180)).sum()),
                                   '>180': int((seconds > 180).sum()), '==0': int((seconds == 0).sum())},
        'published_range': [str(published.min()), str(published.max())],
        'collected_range': [str(collected.min()), str(collected.max())],
        'unparseable_timestamps': int(collected.isna().sum() + published.isna().sum()),
    }
    if reference_ids is not None:
        ref = set(reference_ids)
        got = set(ids.dropna())
        report['reference_ids'] = len(ref)
        report['missing_from_reference'] = len(ref - got)
        report['not_in_reference'] = len(got - ref)
    if report['duplicate_video_id']:
        issues.append('duplicate_video_id')
    if report['duration_parse_failed']:
        issues.append('duration_parse_failed')
    if report['duration_bands_seconds']['>180']:
        issues.append('videos_longer_than_180s: short filtresi kesin sure filtresi degil')
    if report['duration_bands_seconds']['==0']:
        issues.append('zero_duration (P0D): canli/ozel icerik olabilir, modelden dislanmali')
    if set(report['search_order_values']) == {'relevance'}:
        issues.append('search_order=relevance: sonuca gore secim yanliligi riski')
    report['issues'] = issues
    return report


def main():
    parser = argparse.ArgumentParser(description='21 sutunlu YouTube veri seti dogrulayici (yalniz sayim raporu)')
    parser.add_argument('csv', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = validate(args.csv)
    text = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
