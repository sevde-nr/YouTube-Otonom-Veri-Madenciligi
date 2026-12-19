from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi
DATA = ROOT / 'data' / 'processed' / 'youtube_dataset_model_ready.csv'
OUT = ROOT / 'outputs' / 'strategy'
BINS = [0, 15, 30, 45, 60]
LABELS = ['1-15', '16-30', '31-45', '46-60']
DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
MIN_N = 15


def ranking(df, columns, min_n=MIN_N):
    grouped = df.groupby(columns, observed=True, dropna=False).agg(
        n=('views_per_day', 'size'), median_views_day=('views_per_day', 'median'),
        median_age_days=('video_age_days', 'median')
    ).reset_index()
    grouped = grouped[grouped['n'] >= min_n].copy()
    if grouped.empty:
        return grouped
    baseline = float(df['views_per_day'].median())
    grouped['shrink_median'] = (grouped['n'] * grouped['median_views_day'] + 30 * baseline) / (grouped['n'] + 30)
    grouped = grouped.sort_values(['shrink_median', 'n'], ascending=[False, False])
    return grouped


def run(topic=None, min_samples=15):
    OUT.mkdir(parents=True, exist_ok=True)
    require_usable(DATA, 'derived')
    df = pd.read_csv(DATA)
    required = ['topic', 'duration_seconds', 'publish_hour', 'publish_day_number', 'views_per_day', 'video_age_days']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Eksik kolonlar: {missing}')
    for col in required[1:]:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=required).copy()
    df = df[df['views_per_day'].ge(0) & df['duration_seconds'].between(1, 60) & df['publish_hour'].between(0,23)]
    df['duration_band'] = pd.cut(df['duration_seconds'], bins=BINS, labels=LABELS, include_lowest=True)
    # pandas weekday: Monday=0, but verify source encoding in original feature engineering before changing this mapping.
    df['weekday'] = df['publish_day_number'].map(dict(enumerate(DAYS)))
    choices = sorted(df['topic'].unique().tolist())
    if topic and topic.lower() not in [x.lower() for x in choices]:
        raise ValueError('Gecersiz konu. Secenekler: ' + ', '.join(choices))
    if topic:
        topic = next(x for x in choices if x.lower() == topic.lower())
        df = df[df['topic'] == topic].copy()
    if df.empty:
        raise ValueError('Analiz icin veri yok.')
    duration = ranking(df, ['topic','duration_band'], min_samples)
    if duration.empty:
        duration = ranking(df, ['topic','duration_band'], max(3, min_samples//2))
    weekday = ranking(df, ['weekday'], min_samples)
    hour = ranking(df, ['publish_hour'], min_samples)
    for name, table in [('topic_duration_ranking',duration),('weekday_ranking',weekday),('hour_ranking',hour)]:
        table.to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig')
    best = duration.iloc[0] if len(duration) else None
    day = weekday.iloc[0] if len(weekday) else None
    hr = hour.iloc[0] if len(hour) else None
    report = {
        'method': 'EDA descriptive ranking with 30-sample shrinkage, not a trained forecasting model',
        'topic_filter': topic, 'n_videos': len(df), 'min_samples':min_samples,
        'topic': str(best['topic']) if best is not None else None,
        'duration_band_seconds': str(best['duration_band']) if best is not None else None,
        'duration_support_n': int(best['n']) if best is not None else 0,
        'weekday_utc': str(day['weekday']) if day is not None else None,
        'hour_utc': int(hr['publish_hour']) if hr is not None else None,
        'hour_support_n': int(hr['n']) if hr is not None else 0,
        'observed_duration_median_views_per_day': round(float(best['median_views_day']),2) if best is not None else None,
        'warnings': [
            'Descriptive associations; cannot establish causal optimal topic, time, or duration.',
            'Day and hour rankings are marginal; their combined performance has NOT been validated.',
            'Lifetime views/day has a strong video-age bias and is not a fixed-horizon future forecast.',
            'Dataset is search-query-selected, not a representative sample of all Shorts.',
            'The temporal holdout of prior ML models was worse than Dummy; no validated predictive score is supplied.',
            'Publish times are UTC; convert to target audience timezone before scheduling.'
        ]
    }
    (OUT / 'strategy_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print('\nRapor:', OUT)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--topic',default=None,help='Orn: Science')
    parser.add_argument('--min-samples',type=int,default=MIN_N)
    args=parser.parse_args()
    run(args.topic,args.min_samples)
