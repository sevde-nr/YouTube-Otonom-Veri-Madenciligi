from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi
DATA = ROOT / 'data' / 'processed' / 'youtube_dataset_model_ready.csv'
OUT = ROOT / 'outputs' / 'modeling'
TARGET = 'log_views_per_day'
CONTENT = ['topic', 'duration_seconds', 'title_length_chars', 'title_word_count',
           'has_description', 'has_tags', 'publish_hour', 'publish_day_number', 'is_weekend']
CHANNEL = ['channel_subscriber_count', 'channel_video_count', 'channel_total_view_count',
           'log_channel_subscribers', 'channel_avg_views_per_video']


def pipeline(model, features, scale=False):
    categorical = ['topic']
    numeric = [c for c in features if c not in categorical]
    num_steps = [('impute', SimpleImputer(strategy='median', add_indicator=True))]
    if scale:
        num_steps.append(('scale', StandardScaler()))
    pre = ColumnTransformer([
        ('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                                  ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical),
        ('numeric', Pipeline(num_steps), numeric)
    ])
    return Pipeline([('preprocess', pre), ('model', model)])


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    require_usable(DATA, 'derived')
    df = pd.read_csv(DATA)
    df['published_at'] = pd.to_datetime(df['published_at'], utc=True, errors='coerce')
    df[TARGET] = pd.to_numeric(df[TARGET], errors='coerce')
    df = df.dropna(subset=[TARGET, 'channel_id', 'published_at']).reset_index(drop=True)
    if df['channel_id'].nunique() < 3 or len(df) < 30:
        raise ValueError('Veri, kanal bazli ve zamansal test icin yetersiz.')
    date_sorted = df.sort_values('published_at').index.to_numpy()
    cutoff = int(len(df) * 0.8)
    group_train, group_test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(df, groups=df['channel_id']))
    splits = {'channel_holdout': (group_train, group_test),
              'temporal_holdout': (date_sorted[:cutoff], date_sorted[cutoff:])}
    candidates = {'Dummy': lambda: DummyRegressor(strategy='median'),
                  'Ridge': lambda: Ridge(alpha=10),
                  'RandomForest': lambda: RandomForestRegressor(n_estimators=180, min_samples_leaf=3, max_features=0.85, n_jobs=-1, random_state=42),
                  'HistGradientBoosting': lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, l2_regularization=5, min_samples_leaf=15, random_state=42)}
    rows = []
    best = {}
    for split_name, (tr, te) in splits.items():
        y_train, y_test = df.iloc[tr][TARGET], df.iloc[te][TARGET]
        for feature_set, columns in {'content_time': CONTENT, 'content_time_channel_snapshot': CONTENT + CHANNEL}.items():
            for model_name, factory in candidates.items():
                estimator = pipeline(factory(), columns, scale=(model_name == 'Ridge'))
                estimator.fit(df.iloc[tr][columns], y_train)
                pred = estimator.predict(df.iloc[te][columns])
                row = {'split': split_name, 'feature_set': feature_set, 'model': model_name,
                       'n_train': len(tr), 'n_test': len(te),
                       'mae': float(mean_absolute_error(y_test, pred)),
                       'rmse': float(np.sqrt(mean_squared_error(y_test, pred))),
                       'r2': float(r2_score(y_test, pred))}
                rows.append(row)
                print(f"{split_name:17s} {feature_set:29s} {model_name:20s} MAE={row['mae']:.3f} RMSE={row['rmse']:.3f} R2={row['r2']:.3f}")
                if feature_set == 'content_time' and model_name != 'Dummy':
                    existing = best.get(split_name)
                    if existing is None or row['mae'] < existing[0]:
                        best[split_name] = (row['mae'], estimator, columns, te, model_name)
    results = pd.DataFrame(rows).sort_values(['split', 'feature_set', 'mae'])
    results.to_csv(OUT / 'model_comparison.csv', index=False)
    for split_name, (score, estimator, cols, te, name) in best.items():
        importance = permutation_importance(estimator, df.iloc[te][cols], df.iloc[te][TARGET],
                                            scoring='neg_mean_absolute_error', n_repeats=3,
                                            random_state=42, n_jobs=1)
        imp = pd.DataFrame({'feature': cols, 'mae_increase': importance.importances_mean,
                            'std': importance.importances_std}).sort_values('mae_increase', ascending=False)
        imp.to_csv(OUT / f'feature_importance_{split_name}.csv', index=False)
    report = {
        'target': TARGET,
        'target_warning': 'Lifetime views/day is not fixed-horizon growth; video age bias remains.',
        'channel_snapshot_warning': 'Channel metrics are collection-time snapshots, not historical publication-time features.',
        'n_videos': len(df), 'n_channels': int(df['channel_id'].nunique()),
        'channel_overlap_group_split': len(set(df.iloc[group_train]['channel_id']) & set(df.iloc[group_test]['channel_id'])),
        'temporal_test_from': df.iloc[date_sorted[cutoff]]['published_at'].isoformat(),
        'content_features': CONTENT, 'snapshot_features': CHANNEL,
        'selection_warning': 'Model selection on holdout is exploratory; final evaluation requires untouched or cross-validated test data.'
    }
    (OUT / 'experiment_info.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\nRapor:', OUT / 'model_comparison.csv')


if __name__ == '__main__':
    run()
