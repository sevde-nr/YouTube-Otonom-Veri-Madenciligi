from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, ks_2samp

ROOT = Path(__file__).resolve().parents[1]
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi
DATA = ROOT / 'data' / 'processed' / 'youtube_dataset_model_ready.csv'
OUT = ROOT / 'outputs' / 'target_diagnostics'
TARGET = 'log_views_per_day'
NUMERIC = ['video_age_days', 'views_per_day', 'view_count', TARGET, 'channel_subscriber_count']


def describe(part, name):
    return {
        'split': name, 'n': int(len(part)),
        'unique_channels': int(part['channel_id'].nunique()),
        'first_published_at': part['published_at'].min().isoformat(),
        'last_published_at': part['published_at'].max().isoformat(),
        'age_days_median': float(part['video_age_days'].median()),
        'age_days_p25': float(part['video_age_days'].quantile(.25)),
        'age_days_p75': float(part['video_age_days'].quantile(.75)),
        'views_day_median': float(part['views_per_day'].median()),
        'target_mean': float(part[TARGET].mean()),
        'target_median': float(part[TARGET].median()),
        'target_std': float(part[TARGET].std()),
        'target_p10': float(part[TARGET].quantile(.1)),
        'target_p90': float(part[TARGET].quantile(.9)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    require_usable(DATA, 'derived')
    df = pd.read_csv(DATA)
    df['published_at'] = pd.to_datetime(df['published_at'], errors='coerce', utc=True)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=['published_at', 'channel_id', TARGET, 'video_age_days', 'views_per_day'])
    df = df.sort_values('published_at').reset_index(drop=True)
    cutoff = int(len(df) * .8)
    train, test = df.iloc[:cutoff], df.iloc[cutoff:]

    summary = pd.DataFrame([describe(train, 'train_oldest_80pct'), describe(test, 'test_newest_20pct')])
    summary.to_csv(OUT / 'temporal_split_summary.csv', index=False)
    train_channels = set(train['channel_id'])
    test_channels = set(test['channel_id'])

    correlations = []
    for feature in ['video_age_days', 'view_count', 'channel_subscriber_count']:
        for name, part in [('all', df), ('train', train), ('test', test)]:
            valid = part[[feature, TARGET]].dropna()
            corr, pval = spearmanr(valid[feature], valid[TARGET]) if len(valid) > 2 else (np.nan, np.nan)
            correlations.append({'feature': feature, 'partition': name, 'n': len(valid),
                                 'spearman_rho': corr, 'p_value': pval})
    pd.DataFrame(correlations).to_csv(OUT / 'target_correlations.csv', index=False)

    edges = [0, 1, 7, 30, 90, 365, 730, np.inf]
    labels = ['<1d', '1-7d', '7-30d', '30-90d', '90-365d', '1-2y', '>2y']
    df['age_bucket'] = pd.cut(df['video_age_days'], bins=edges, labels=labels, include_lowest=True)
    df['partition'] = np.where(df.index < cutoff, 'train', 'test')
    buckets = df.groupby(['partition', 'age_bucket'], observed=False).agg(
        n=('video_id', 'size'), median_views_day=('views_per_day', 'median'),
        median_target=(TARGET, 'median')).reset_index()
    buckets.to_csv(OUT / 'age_bucket_comparison.csv', index=False)

    topics = df.groupby(['partition', 'topic'], observed=False).agg(
        n=('video_id', 'size'), median_target=(TARGET, 'median')).reset_index()
    topics.to_csv(OUT / 'topic_distribution.csv', index=False)
    monthly = df.assign(publish_month=df['published_at'].dt.strftime('%Y-%m')).groupby(
        'publish_month', as_index=False).agg(n=('video_id', 'size'), median_target=(TARGET, 'median'))
    monthly.to_csv(OUT / 'publication_month_summary.csv', index=False)

    ks = ks_2samp(train[TARGET], test[TARGET])
    report = {
        'n_total': len(df), 'n_train': len(train), 'n_test': len(test),
        'temporal_cutoff': test['published_at'].min().isoformat(),
        'train_test_shared_channels': len(train_channels & test_channels),
        'test_unique_channels': len(test_channels),
        'test_channels_unseen_in_train': len(test_channels - train_channels),
        'ks_target_statistic': float(ks.statistic), 'ks_target_p_value': float(ks.pvalue),
        'target_mean_difference_test_minus_train': float(test[TARGET].mean() - train[TARGET].mean()),
        'target_age_note': 'Lifetime views / video age is not a fixed-time-window growth target.',
        'temporal_note': 'This holdout sorts by publication date; it may include overlapping channels and collection-time snapshot information.',
        'sampling_note': 'Search relevance sample; associations are not causal.',
        'target_comparison_note': 'Age and target share a denominator by construction. Correlation does not establish independent causal effect.'
    }
    (OUT / 'diagnostics_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(train[TARGET], bins=30, density=True, alpha=.55, label='Train (oldest 80%)')
    ax.hist(test[TARGET], bins=30, density=True, alpha=.55, label='Test (newest 20%)')
    ax.set(xlabel=TARGET, ylabel='Density', title='Train / test target distribution')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'target_distribution.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for part, name in [(train, 'Train'), (test, 'Test')]:
        ax.scatter(part['video_age_days'].clip(lower=.01), part[TARGET], alpha=.3, s=12, label=name)
    ax.set_xscale('log')
    ax.set(xlabel='Video age (days, log axis)', ylabel=TARGET, title='Age versus target')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'age_vs_target.png', dpi=160)
    plt.close(fig)

    print('Train:', len(train), '| Test:', len(test))
    print('Test baslangici:', report['temporal_cutoff'])
    print('Medyan video yasi (gun):', round(train['video_age_days'].median(), 2), '/', round(test['video_age_days'].median(), 2))
    print('Medyan views/day:', round(train['views_per_day'].median(), 2), '/', round(test['views_per_day'].median(), 2))
    print('Hedef ortalamasi:', round(train[TARGET].mean(), 3), '/', round(test[TARGET].mean(), 3))
    print('Hedef dagilim farki (KS):', round(float(ks.statistic), 3), '| p:', format(float(ks.pvalue), '.3g'))
    print('Testte egitimde gorulmeyen kanal:', report['test_channels_unseen_in_train'])
    print('Rapor:', OUT)


if __name__ == '__main__':
    main()
