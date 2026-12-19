"""Academic data-mining experiment on OUR OWN collector data (YouTube Data API, local only).

Permission: policy.academic_course_experiment in config/data_sources.json (separate, default-off, user
approved 2026-12-17). It is NOT a YouTube permission; derived_metrics_allowed stays false. Conditions:
raw h24 view count targets only (no growth / like ratios, no within-strata "viral" labels), fixed absolute
threshold, local use for the course report, outputs expire with the collector's 30-day retention, learned
decisions only in shadow mode.

Problems (pre-publication prediction, features known BEFORE upload):
  * classification: h24_views >= 1000 (fixed absolute threshold, configurable)
  * regression:     log1p(h24_views) (main) and raw h24_views (secondary, heavy-tailed)
h24 = the collector's fixed-horizon snapshot taken 24 +- 6 h after publishedAt (not after discovery).

Validation (patient-wise analogue = channel-wise):
  * temporal_channel: chronological 60/20/20 with a gap, val/test rows of channels seen earlier removed,
    3 seeds; model + hyper-parameter + threshold selection on validation only.
  * group_cv: 5-fold GroupKFold by channel; selection on an inner channel-disjoint validation split.

Steps (each writes step_<name>.json so the work can be split into short calls): eda, temporal, group, final.
`final` trains the decision bundle (bootstrap ensemble of the validation-selected algorithm on the
content-only feature set) used by 38_learned_decision.py in shadow mode.

Synthetic mode (`--source synthetic`) runs the identical pipeline on generated data; every output is
labelled SENTETIK and can never drive or be presented as a real-data decision.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data_sources import DataSourceError, academic_policy, require_academic_allowed, require_usable  # noqa: E402

DB = ROOT / 'data' / 'prospective' / 'collector.sqlite'
EXPERIMENTS = ROOT / 'outputs' / 'experiments'
N_JOBS = int(os.environ.get('YTO_DM_N_JOBS', '2'))
THRESHOLD = 1000
GAP_HOURS = 6.0
H24_AGE_RANGE = (18.0, 30.0)
REF_TOLERANCE_HOURS = 0.01
MAX_SECONDS = 180
RETENTION_DAYS = 30
SEEDS = (0, 1, 2)
TSI = timezone(timedelta(hours=3))
ALL_STEPS = ('eda', 'temporal', 'group', 'final')
KNOWN_CATEGORIES = ('22', '27', '28', '24')
LANG_GROUPS = {'en': 'en', 'hi': 'hi'}


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'src' / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dm = _load('dm_core_real', '22_dm_core.py')

# Feature sets. Only attributes fixed BEFORE upload. weekday is NOT used: the labelled data cover 3
# consecutive weekdays only, so a weekday effect cannot be separated from the collection period.
CONTENT_NUMERIC = ['duration_seconds', 'hour_sin', 'hour_cos', 'title_chars', 'title_words', 'title_has_number',
                   'title_has_question', 'title_caps_ratio', 'n_tags', 'has_description', 'has_caption',
                   'made_for_kids', 'is_hd']
CHANNEL_NUMERIC = ['log_subscribers', 'subscribers_hidden']
CATEGORICAL = ['topic', 'duration_bucket', 'lang_group', 'category_group']
TEXT = 'title'
TIME_FEATURES = ('hour_sin', 'hour_cos')
FEATURE_SETS = {
    'full': CONTENT_NUMERIC + CHANNEL_NUMERIC,      # + channel size proxy (see channel_snapshot_note)
    'content_only': CONTENT_NUMERIC,                # content + publish hour (comparison)
    'content_no_time': [c for c in CONTENT_NUMERIC if c not in TIME_FEATURES],   # decision bundle: no hour/day input
}
DECISION_FSET = 'content_no_time'   # publish time is operational scheduling (10/14/18 TSI), not a model input
POST_PUBLICATION = {'h24_views', 'h24_age_hours', 'h24_measured_at', 'h24_status', 't0_views', 't0_age_hours',
                    'like_count', 'comment_count', 'discovered_at', 'age_at_discovery_hours', 'run_id', 'query',
                    'last_updated', 'video_id', 'channel_measured_at', 'channel_id', 'published_at'}
NOT_DONE = [
    {'deney': 'Kanal-buyuklugu katmanlarinda ust %20 "viral" etiketi', 'neden': 'Turetilmis basari skoru; akademik izin kosullari disinda (sabit mutlak esik kullanildi).'},
    {'deney': 'Buyume orani / izlenme hizi / begeni orani hedefleri', 'neden': 'III.E.4.h turetilmis metrik; politika metni acik yasak kapsaminda degerlendirildi.'},
    {'deney': 'h48/h72/h168 ufuklari', 'neden': 'Toplama 18 Ara 23:59 TSI bitiyor; h72 3 video, h168 0 video. Etiket uydurulmaz.'},
    {'deney': 'Haftanin gunu etkisi', 'neden': 'Etiketli veri yalniz 3 ardisik gunu kapsiyor; donem etkisinden ayrilamaz.'},
    {'deney': 'Lisansli Zenodo/HF verisiyle egitim', 'neden': 'Kullanici karari (17 Ara): egitime kapali.'},
    {'deney': 'Kendi kanal sonuclariyla geri bildirim ogrenimi', 'neden': 'own_channel_feedback_allowed=false; yeterli kendi sonuc yok.'},
    {'deney': 'XGBoost', 'neden': 'Kurulu degil; kurulum kullanici onayi ister (kurulursa otomatik dahil edilir).'},
]


# --------------------------------------------------------------------------- data
def _ts(v):
    return pd.to_datetime(v, utc=True, errors='coerce')


def extract(db_path=DB, registry=None):
    """Read-only extraction (sqlite mode=ro). Gate: registered source + academic permission."""
    require_usable(db_path, 'academic_experiment', registry=registry)
    uri = Path(db_path).resolve().as_uri() + '?mode=ro'
    conn = sqlite3.connect(uri, uri=True)
    try:
        q = """
        SELECT v.video_id, v.channel_id, v.published_at, v.discovered_at, v.topic, v.title, v.tags_json,
               v.has_description, v.category_id, v.default_language, v.default_audio_language,
               v.duration_seconds, v.definition, v.caption, v.made_for_kids,
               h.view_count AS h24_views, h.age_hours AS h24_age_hours, h.status AS h24_status,
               h.measured_at AS h24_measured_at,
               t.view_count AS t0_views, t.age_hours AS t0_age_hours,
               cs.subscriber_count AS channel_subscribers, cs.subscribers_hidden AS channel_subscribers_hidden,
               cs.measured_at AS channel_measured_at
        FROM videos v
        LEFT JOIN video_snapshots h ON h.video_id = v.video_id AND h.horizon = 'h24'
        LEFT JOIN video_snapshots t ON t.video_id = v.video_id AND t.horizon = 't0'
        LEFT JOIN (SELECT channel_id, subscriber_count, subscribers_hidden, MIN(measured_at) AS measured_at
                   FROM channel_snapshots GROUP BY channel_id) cs ON cs.channel_id = v.channel_id
        """
        df = pd.read_sql_query(q, conn)
    finally:
        conn.close()
    df.attrs['data_origin'] = 'prospective_academic'
    return df


def make_synthetic(n=1900, seed=0):
    """Same schema as extract(); known signal so the pipeline can be checked. NOT real performance."""
    rng = np.random.default_rng(seed)
    topics = ['Artificial Intelligence', 'General Knowledge', 'Geography', 'Science', 'Space', 'Technology']
    t_eff = dict(zip(topics, [0.1, 0.3, -0.2, 0.0, 0.4, -0.3]))
    start = datetime(2026, 12, 14, 12, tzinfo=timezone.utc)
    pub = [start + timedelta(hours=float(h)) for h in np.sort(rng.uniform(0, 70, n))]
    n_ch = int(n * 0.9)
    ch_subs = np.exp(rng.normal(8, 2.5, n_ch)).astype(int)
    ch = rng.integers(0, n_ch, n)
    topic = rng.choice(topics, n)
    dur = np.clip(rng.gamma(3, 15, n), 5, 180).round()
    words = ['why', 'how', 'facts', 'space', 'earth', 'ai', 'secret', 'amazing', 'science', 'planet', 'robot', 'did']
    titles = [' '.join(rng.choice(words, rng.integers(3, 9))) + ('?' if rng.random() < .3 else '') for _ in range(n)]
    hour = np.array([p.hour for p in pub])
    lin = (0.45 * np.log1p(ch_subs[ch]) + np.array([t_eff[t] for t in topic]) - 0.006 * np.abs(dur - 30)
           + 0.25 * np.cos(2 * np.pi * (hour - 15) / 24) + rng.normal(0, 1.2, n) + 2.5)
    views = np.expm1(np.clip(lin, 0, 18)).round()
    df = pd.DataFrame({
        'video_id': [f'syn{i:05d}' for i in range(n)], 'channel_id': [f'ch{c}' for c in ch],
        'published_at': [p.isoformat() for p in pub],
        'discovered_at': [(p + timedelta(hours=float(rng.uniform(1, 12)))).isoformat() for p in pub],
        'topic': topic, 'title': titles, 'tags_json': ['[]'] * n, 'has_description': rng.integers(0, 2, n),
        'category_id': rng.choice(['22', '27', '28', '24', '10'], n), 'default_language': 'en',
        'default_audio_language': rng.choice(['en', 'hi', 'es'], n, p=[.7, .2, .1]), 'duration_seconds': dur,
        'definition': 'hd', 'caption': 'false', 'made_for_kids': 0,
        'h24_views': views, 'h24_age_hours': rng.uniform(18, 30, n), 'h24_status': 'ok',
        't0_views': (views * rng.uniform(.05, .5, n)).round(), 't0_age_hours': rng.uniform(1, 12, n),
        'channel_subscribers': ch_subs[ch], 'channel_subscribers_hidden': 0,
    })
    df['h24_measured_at'] = [(_ts(p) + pd.Timedelta(hours=a)).isoformat() for p, a in zip(df['published_at'], df['h24_age_hours'])]
    df['channel_measured_at'] = df['discovered_at']
    df.attrs['data_origin'] = 'synthetic'
    return df


def clean(df):
    """Returns (clean, log, checks). The target is never imputed; every removal is counted."""
    origin = df.attrs.get('data_origin')
    log = [{'adim': 'baslangic (toplayicidaki tum videolar)', 'satir': int(len(df)), 'cikarilan': 0}]

    def step(name, frame):
        log.append({'adim': name, 'satir': int(len(frame)), 'cikarilan': int(log[-1]['satir'] - len(frame))})
        return frame
    out = df.copy()
    out['published_at'] = _ts(out['published_at'])
    out = step('gecersiz yayin zamani', out[out['published_at'].notna()])
    out = step('tekrarlanan video_id', out.sort_values('published_at').drop_duplicates('video_id', keep='first'))
    out = step('h24 olcumu yok (henuz 24 sa dolmadi veya olcum kacti; hedef doldurulmaz)', out[out['h24_views'].notna()])
    out = step('h24 durumu ok degil', out[out['h24_status'] == 'ok'])
    out['h24_views'] = pd.to_numeric(out['h24_views'], errors='coerce')
    out = step('h24 izlenme negatif/gecersiz', out[out['h24_views'] >= 0])
    out['h24_age_hours'] = pd.to_numeric(out['h24_age_hours'], errors='coerce')
    lo, hi = H24_AGE_RANGE
    out = step(f'h24 olcum yasi {lo:g}-{hi:g} sa disi', out[out['h24_age_hours'].between(lo, hi)])
    # Reference check: age_hours must equal measured_at - published_at (h24 counted from PUBLICATION).
    age_pub = (_ts(out['h24_measured_at']) - out['published_at']).dt.total_seconds() / 3600
    dev = (age_pub - out['h24_age_hours']).abs()
    out = step(f'h24 referans sapmasi > {REF_TOLERANCE_HOURS} sa', out[dev.loc[out.index] <= REF_TOLERANCE_HOURS])
    out['duration_seconds'] = pd.to_numeric(out['duration_seconds'], errors='coerce')
    out = step('eksik sure', out[out['duration_seconds'].notna()])
    out = step(f'sure 1..{MAX_SECONDS} sn disi', out[out['duration_seconds'].between(1, MAX_SECONDS)])
    out['title'] = out['title'].fillna('').astype(str).str.strip()
    out['topic'] = out['topic'].fillna('unknown').astype(str)
    t0 = pd.to_numeric(out.get('t0_views'), errors='coerce')
    disc = _ts(out['discovered_at']) if 'discovered_at' in out else None
    ch_meas = _ts(out['channel_measured_at'])
    ch_lag = (ch_meas - out['published_at']).dt.total_seconds() / 3600
    checks = {
        'h24_reference': 'yayin zamani (publishedAt)',
        'h24_reference_max_deviation_hours': float(dev.max()) if len(dev) else None,
        'h24_age_hours': {'min': float(out['h24_age_hours'].min()), 'median': float(out['h24_age_hours'].median()),
                          'max': float(out['h24_age_hours'].max())},
        'h24_age_from_discovery_hours_median': float(((_ts(out['h24_measured_at']) - disc).dt.total_seconds() / 3600).median())
        if disc is not None else None,
        'non_monotonic_t0_gt_h24': int((t0 > out['h24_views']).sum()),
        'channel_subscribers_missing': int(out['channel_subscribers'].isna().sum()),
        'channel_snapshot_lag_hours': {'median': float(ch_lag.median()), 'min': float(ch_lag.min()), 'max': float(ch_lag.max())},
        'channel_snapshot_note': ('Abone sayisi kanalin ilk goruldugu toplamada olculur (yayindan once veya sonra). '
                                  'Yayin oncesi abone sayisinin vekili; video kaynakli artis kucuk varsayilir. '
                                  'Karar modeli bu ozelligi KULLANMAZ (content_only).'),
        'not_normalised_by_age': 'h24 izlenme yasa gore olceklenmedi (18-30 sa penceresi ham birakildi).',
    }
    out = out.reset_index(drop=True)
    out.attrs['data_origin'] = origin
    return out, log, checks


def features(df):
    X = dm.build_features(df.assign(caption=df['caption'].astype(str)))
    lang = df['default_audio_language'].fillna(df.get('default_language')).fillna('unknown').astype(str).str.lower()
    X['lang_group'] = lang.str.split('-').str[0].map(lambda s: LANG_GROUPS.get(s, 'other')).values
    cat = df['category_id'].astype(str)
    X['category_group'] = cat.where(cat.isin(KNOWN_CATEGORIES), 'other').values
    X['made_for_kids'] = pd.to_numeric(df['made_for_kids'], errors='coerce').fillna(0).astype(int).values
    X['is_hd'] = (df['definition'].astype(str).str.lower() == 'hd').astype(int).values
    X['hour_tsi'] = X['published_at'].dt.tz_convert(TSI).dt.hour.values
    X['video_id'] = df['video_id'].values
    return X


def feature_cols(fset):
    return FEATURE_SETS[fset] + CATEGORICAL + [TEXT]


def leakage_check(cols):
    bad = sorted(c for c in cols if c in POST_PUBLICATION or c in dm.FORBIDDEN or 'views' in c or c.startswith(('t0_', 'h24_')))
    if bad:
        raise dm.LeakageError(f'Yayin sonrasi / sizinti riskli ozellik: {bad}')
    return True


def targets(df, threshold=THRESHOLD):
    v = df['h24_views'].astype(float).values
    return (v >= threshold).astype(int), np.log1p(v), v


# --------------------------------------------------------------------------- models
def preprocessor(numeric, text=True):
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    parts = [('num', StandardScaler(), list(numeric)), ('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL)]
    if text:
        parts.append(('txt', TfidfVectorizer(min_df=3, max_features=300, ngram_range=(1, 2)), TEXT))
    return ColumnTransformer(parts, sparse_threshold=0.0)


def _xgb():
    try:
        import xgboost
        return xgboost
    except ImportError:
        return None


def classifier_grid(seed, numeric):
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeClassifier
    P = lambda m, text=True: Pipeline([('pre', preprocessor(numeric, text)), ('m', m)])  # noqa: E731
    g = {
        'dummy_prior': [('prior', P(DummyClassifier(strategy='prior'), False))],
        'logreg': [(f'C={c}', P(LogisticRegression(max_iter=3000, C=c, class_weight='balanced'))) for c in (0.1, 1.0)],
        'decision_tree': [(f'depth={d}', P(DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, class_weight='balanced',
                                                                   random_state=seed), False)) for d in (4, 8)],
        'random_forest': [(f'leaf={l}', P(RandomForestClassifier(n_estimators=150, min_samples_leaf=l, class_weight='balanced_subsample',
                                                                  n_jobs=N_JOBS, random_state=seed))) for l in (5, 20)],
        'extra_trees': [(f'leaf={l}', P(ExtraTreesClassifier(n_estimators=150, min_samples_leaf=l, class_weight='balanced_subsample',
                                                              n_jobs=N_JOBS, random_state=seed))) for l in (5, 20)],
        'hist_gb': [(f'lr={lr}', P(HistGradientBoostingClassifier(max_iter=150, learning_rate=lr, early_stopping=False,
                                                                   class_weight='balanced', random_state=seed), False)) for lr in (0.03, 0.1)],
    }
    xgb = _xgb()
    if xgb is not None:
        g['xgboost'] = [(f'depth={d}', P(xgb.XGBClassifier(n_estimators=200, max_depth=d, learning_rate=0.05, subsample=0.8,
                                                           n_jobs=N_JOBS, random_state=seed, eval_metric='logloss'), False)) for d in (3, 6)]
    return g


def regressor_grid(seed, numeric):
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeRegressor
    P = lambda m, text=True: Pipeline([('pre', preprocessor(numeric, text)), ('m', m)])  # noqa: E731
    g = {
        'dummy_mean': [('mean', P(DummyRegressor(), False))],
        'ridge': [(f'alpha={a}', P(Ridge(alpha=a))) for a in (1.0, 10.0)],
        'decision_tree': [(f'depth={d}', P(DecisionTreeRegressor(max_depth=d, min_samples_leaf=20, random_state=seed), False)) for d in (4, 8)],
        'random_forest': [(f'leaf={l}', P(RandomForestRegressor(n_estimators=150, min_samples_leaf=l, n_jobs=N_JOBS,
                                                                 random_state=seed))) for l in (5, 20)],
        'extra_trees': [(f'leaf={l}', P(ExtraTreesRegressor(n_estimators=150, min_samples_leaf=l, n_jobs=N_JOBS,
                                                             random_state=seed))) for l in (5, 20)],
        'hist_gb': [(f'lr={lr}', P(HistGradientBoostingRegressor(max_iter=150, learning_rate=lr, early_stopping=False,
                                                                  random_state=seed), False)) for lr in (0.03, 0.1)],
    }
    xgb = _xgb()
    if xgb is not None:
        g['xgboost'] = [(f'depth={d}', P(xgb.XGBRegressor(n_estimators=200, max_depth=d, learning_rate=0.05, subsample=0.8,
                                                          n_jobs=N_JOBS, random_state=seed), False)) for d in (3, 6)]
    return g


class TopicRateBaseline:
    """Non-ML baseline: train rate (or mean log views) per topic x duration bucket, shrunk to the topic value."""

    def __init__(self, kind='cls', k=20):
        self.kind, self.k = kind, k

    def fit(self, X, y):
        d = X[['topic', 'duration_bucket']].assign(y=np.asarray(y, dtype=float))
        self.prior = float(d['y'].mean())
        self.topic = d.groupby('topic')['y'].mean().to_dict()
        self.cell = {k: (r['mean'], r['count']) for k, r in d.groupby(['topic', 'duration_bucket'])['y'].agg(['mean', 'count']).iterrows()}
        return self

    def _p(self, X):
        out = []
        for t, b in zip(X['topic'], X['duration_bucket']):
            base = self.topic.get(t, self.prior)
            m, c = self.cell.get((t, b), (base, 0))
            out.append((m * c + base * self.k) / (c + self.k))
        return np.array(out)

    def predict_proba(self, X):
        p = self._p(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self._p(X)


def channel_size_baseline(kind):
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler
    pre = ColumnTransformer([('num', StandardScaler(), CHANNEL_NUMERIC)])
    return Pipeline([('pre', pre), ('m', LogisticRegression(max_iter=2000) if kind == 'cls' else LinearRegression())])


# --------------------------------------------------------------------------- metrics
def class_metrics(y, p, thr):
    from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                                 confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    pred = (p >= thr).astype(int)
    two = len(set(y)) > 1
    return {'n': int(len(y)), 'prevalence': float(y.mean()), 'threshold': float(thr),
            'accuracy': float(accuracy_score(y, pred)), 'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'precision': float(precision_score(y, pred, zero_division=0)), 'recall': float(recall_score(y, pred, zero_division=0)),
            'f1': float(f1_score(y, pred, zero_division=0)), 'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
            'roc_auc': float(roc_auc_score(y, p)) if two else None, 'pr_auc': float(average_precision_score(y, p)) if two else None,
            'mcc': float(matthews_corrcoef(y, pred)), 'brier': float(brier_score_loss(y, np.clip(p, 0, 1))),
            'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def reg_metrics(y, p):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return {'n': int(len(y)), 'mae': float(mean_absolute_error(y, p)), 'rmse': float(math.sqrt(mean_squared_error(y, p))),
            'r2': float(r2_score(y, p)), 'medae': float(np.median(np.abs(y - p)))}


def best_threshold(y, p):
    """Threshold maximising F1 of the positive class on VALIDATION only."""
    from sklearn.metrics import f1_score
    cands = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 49)))
    if len(cands) == 0 or len(set(y)) < 2:
        return 0.5
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in cands]
    return float(cands[int(np.argmax(scores))])


def channel_bootstrap(fn, groups, n_boot=300, seed=0):
    """95% CI of fn(idx) resampling CHANNELS (videos of a channel are not independent)."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(n_boot):
        pick = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        try:
            v = fn(pick)
        except ValueError:
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) > 20 else [None, None]


# --------------------------------------------------------------------------- splits
def temporal_channel_split(X, fractions=(0.6, 0.2, 0.2), gap_hours=GAP_HOURS):
    t = X['published_at']
    order = t.sort_values(kind='stable').index
    n = len(order)
    a = int(n * fractions[0])
    b = int(n * (fractions[0] + fractions[1]))
    gap = pd.Timedelta(hours=gap_hours)

    def evaluate(cut):
        tr, va, te = order[:cut], order[cut:b], order[b:]
        n_tr, n_va = len(tr), len(va)

        if len(te):
            va = va[t[va] < t[te].min() - gap]

        if len(va):
            tr = tr[t[tr] < t[va].min() - gap]

        purged = {
            'train': int(n_tr - len(tr)),
            'val': int(n_va - len(va))
        }

        before = {'val': int(len(va)), 'test': int(len(te))}
        seen = set(X.loc[tr, 'channel_id'])

        va = va[~X.loc[va, 'channel_id'].isin(seen).values]
        te = te[~X.loc[te, 'channel_id'].isin(
            seen | set(X.loc[va, 'channel_id'])
        ).values]

        parts = {'train': tr, 'val': va, 'test': te}

        info = {
            'gap_hours': gap_hours,
            'method': 'purged_boundaries',
            'adaptive_boundary': bool(cut != a),
            'original_train_boundary': int(a),
            'selected_train_boundary': int(cut),
            'test_boundary': int(b),
            'purged_for_gap': purged,
            'after_gap': before,
            'channel_overlap_removed': {
                'val': before['val'] - len(va),
                'test': before['test'] - len(te)
            },
            'ranges_utc': {
                k: [str(t[i].min()), str(t[i].max())]
                for k, i in parts.items() if len(i)
            }
        }

        return parts, info

    parts, info = evaluate(a)

    if min(map(len, parts.values())) < 30:
        found = False

        for cut in range(a - 1, 29, -1):
            candidate, candidate_info = evaluate(cut)

            if min(map(len, candidate.values())) >= 30:
                parts, info = candidate, candidate_info
                found = True
                break

        if not found:
            raise ValueError(
                'No valid temporal split with fixed test boundary, '
                f'{gap_hours}h gap and minimum 30 rows per part.'
            )

    assert_disjoint(X, parts)

    for earlier, later in (('train', 'val'), ('val', 'test')):
        if t[parts[later]].min() < t[parts[earlier]].max() + gap:
            raise ValueError('Temporal gap violated.')

    print(
        'Temporal split:',
        {k: len(v) for k, v in parts.items()},
        'adaptive:', info['adaptive_boundary'],
        flush=True
    )

    return parts, info


def assert_disjoint(X, parts):
    ids = {k: set(X.loc[v, 'video_id']) for k, v in parts.items()}
    chans = {k: set(X.loc[v, 'channel_id']) for k, v in parts.items()}
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if ids[a] & ids[b]:
            raise dm.LeakageError(f'Ayni video {a} ve {b} bolumunde.')
        if chans[a] & chans[b]:
            raise dm.LeakageError(f'Ayni kanal {a} ve {b} bolumunde (kanal bazli ayrim bozuldu).')
    return True


# --------------------------------------------------------------------------- benchmark core
def fit_select(grid_items, Xtr, ytr, Xv, yv, cols, kind):
    """Fit every candidate on train, pick on VALIDATION (PR-AUC for cls, MAE for reg)."""
    from sklearn.metrics import average_precision_score, mean_absolute_error
    best = None
    for label, model in grid_items:
        model.fit(Xtr[cols], ytr)
        if kind == 'cls':
            pv = model.predict_proba(Xv[cols])[:, 1]
            score = average_precision_score(yv, pv) if len(set(yv)) > 1 else 0.0
            better = best is None or score > best[0]
        else:
            pv = model.predict(Xv[cols])
            score = mean_absolute_error(yv, pv)
            better = best is None or score < best[0]
        if better:
            best = (float(score), label, model, pv)
    return best


def evaluate_split(X, y_cls, y_log, y_raw, parts, seed, fset, raw_target=False, ci=False):
    cols = feature_cols(fset)
    leakage_check(cols)
    numeric = FEATURE_SETS[fset]
    tr, va, te = (parts[k] for k in ('train', 'val', 'test'))
    pos = {k: X.index.get_indexer(v) for k, v in parts.items()}
    Xtr, Xv, Xt = X.loc[tr], X.loc[va], X.loc[te]
    ct, cv, cte = y_cls[pos['train']], y_cls[pos['val']], y_cls[pos['test']]
    lt, lv, lte = y_log[pos['train']], y_log[pos['val']], y_log[pos['test']]
    groups = Xt['channel_id'].values
    out = {'classification': {}, 'regression_log': {}, 'regression_raw': {}, 'fitted': {}}
    from sklearn.metrics import average_precision_score, mean_absolute_error
    for name, items in classifier_grid(seed, numeric).items():
        t0 = time.time()
        score, label, model, pv = fit_select(items, Xtr, ct, Xv, cv, cols, 'cls')
        thr = best_threshold(cv, pv) if name != 'dummy_prior' else 0.5
        pt = model.predict_proba(Xt[cols])[:, 1]
        r = {'params': label, 'val_pr_auc': score, 'val': class_metrics(cv, pv, thr), 'test': class_metrics(cte, pt, thr),
             'fit_seconds': round(time.time() - t0, 2), '_p_test': pt}
        r['test']['fit_seconds'] = r['fit_seconds']   # grid fit+select time on train (same split for all models)
        if ci:
            r['test']['pr_auc_ci95'] = channel_bootstrap(lambda i: average_precision_score(cte[i], pt[i]), groups, seed=seed)
        out['classification'][name] = r
        out['fitted'][('cls', name)] = model
    baselines = {'topic_rate_baseline': TopicRateBaseline('cls')}
    if fset == 'full':
        baselines['channel_size_baseline'] = channel_size_baseline('cls')
    for name, base in baselines.items():
        base.fit(Xtr, ct)
        pv, pt = base.predict_proba(Xv)[:, 1], base.predict_proba(Xt)[:, 1]
        thr = best_threshold(cv, pv)
        r = {'params': 'baseline', 'val_pr_auc': float(average_precision_score(cv, pv)), 'val': class_metrics(cv, pv, thr),
             'test': class_metrics(cte, pt, thr), '_p_test': pt}
        if ci:
            r['test']['pr_auc_ci95'] = channel_bootstrap(lambda i: average_precision_score(cte[i], pt[i]), groups, seed=seed)
        out['classification'][name] = r
    for tgt, (ytr_, yv_, yte_) in (('regression_log', (lt, lv, lte)),) + ((('regression_raw', (y_raw[pos['train']], y_raw[pos['val']], y_raw[pos['test']])),) if raw_target else ()):
        for name, items in regressor_grid(seed, numeric).items():
            t0 = time.time()
            score, label, model, pv = fit_select(items, Xtr, ytr_, Xv, yv_, cols, 'reg')
            pt = model.predict(Xt[cols])
            r = {'params': label, 'val': reg_metrics(yv_, pv), 'test': reg_metrics(yte_, pt), '_p_test': pt}
            r['test']['fit_seconds'] = round(time.time() - t0, 2)
            if tgt == 'regression_log':
                r['test_raw_scale'] = reg_metrics(np.expm1(yte_), np.expm1(pt))
                out['fitted'][('reg', name)] = model
            out[tgt][name] = r
        bl = {'topic_rate_baseline': TopicRateBaseline('reg')}
        if fset == 'full':
            bl['channel_size_baseline'] = channel_size_baseline('reg')
        for name, base in bl.items():
            base.fit(Xtr, ytr_)
            pv, pt = base.predict(Xv), base.predict(Xt)
            r = {'params': 'baseline', 'val': reg_metrics(yv_, pv), 'test': reg_metrics(yte_, pt), '_p_test': pt}
            if tgt == 'regression_log':
                r['test_raw_scale'] = reg_metrics(np.expm1(yte_), np.expm1(pt))
            out[tgt][name] = r
    if ci:   # paired channel bootstrap of MAE difference (selected-by-val learned model vs best baseline)
        reg = out['regression_log']
        learned = [m for m in reg if m not in ('dummy_mean', 'topic_rate_baseline', 'channel_size_baseline')]
        for sel in learned:   # every learned model: the verdict picks by mean validation MAE over seeds
            for b in ('dummy_mean', 'topic_rate_baseline'):
                pb, ps = reg[b]['_p_test'], reg[sel]['_p_test']
                reg[sel]['test'][f'mae_gain_vs_{b}_ci95'] = channel_bootstrap(
                    lambda i: mean_absolute_error(lte[i], pb[i]) - mean_absolute_error(lte[i], ps[i]), groups, seed=seed)
    return out


BASELINES_CLS = ('dummy_prior', 'topic_rate_baseline', 'channel_size_baseline')
BASELINES_REG = ('dummy_mean', 'topic_rate_baseline', 'channel_size_baseline')


def summarise(runs, key='test', scalar_only=True):
    """runs: list of {model: result}. mean/sd over runs of scalar metrics."""
    out = {}
    for name in runs[0]:
        rs = [r[name] for r in runs if name in r]
        keys = [k for k, v in rs[0][key].items() if isinstance(v, (int, float)) and k not in ('n', 'threshold')]
        out[name] = {k: {'mean': float(np.mean([r[key][k] for r in rs if r[key].get(k) is not None])),
                         'sd': float(np.std([r[key][k] for r in rs if r[key].get(k) is not None]))}
                     for k in keys if any(r[key].get(k) is not None for r in rs)}
        if 'confusion_matrix' in rs[0][key]:
            out[name]['confusion_matrix_sum'] = np.sum([r[key]['confusion_matrix'] for r in rs], axis=0).tolist()
    return out


def _strip(d):
    """Drop private arrays before JSON."""
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if not str(k).startswith('_') and k != 'fitted'}
    if isinstance(d, list):
        return [_strip(v) for v in d]
    return d


def select(summary_val, kind):
    learned = {m: s for m, s in summary_val.items() if m not in (BASELINES_CLS if kind == 'cls' else BASELINES_REG)}
    if kind == 'cls':
        return max(learned, key=lambda m: learned[m]['pr_auc']['mean'])
    return min(learned, key=lambda m: learned[m]['mae']['mean'])


def verdict(summary_test, sel_cls, sel_reg, first_run):
    """Pre-declared rule: classification wins only if the channel-bootstrap CI lower bound of the selected
    model's test PR-AUC exceeds the best baseline mean; regression only if the paired MAE-gain CI > 0
    against both dummy and topic baselines."""
    sc, sr = summary_test['classification'], summary_test['regression_log']
    best_base = max(sc[b]['pr_auc']['mean'] for b in BASELINES_CLS if b in sc)
    best_base_name = max((b for b in BASELINES_CLS if b in sc), key=lambda b: sc[b]['pr_auc']['mean'])
    lo = (first_run['classification'][sel_cls]['test'].get('pr_auc_ci95') or [None])[0]
    beats_cls = lo is not None and lo > best_base
    gains = {b: first_run['regression_log'][sel_reg]['test'].get(f'mae_gain_vs_{b}_ci95') for b in ('dummy_mean', 'topic_rate_baseline')}
    beats_reg = all(g and g[0] is not None and g[0] > 0 for g in gains.values())
    return {'selected_classifier': sel_cls, 'selected_regressor': sel_reg,
            'classification': (f"{sel_cls}: test PR-AUC {sc[sel_cls]['pr_auc']['mean']:.3f} (CI alt {lo if lo is None else round(lo, 3)}) "
                               f"vs en iyi temel {best_base_name} {best_base:.3f} -> " + ('GECIYOR' if beats_cls else 'GECEMIYOR')),
            'regression': (f"{sel_reg}: test MAE(log) {sr[sel_reg]['mae']['mean']:.3f}; MAE kazanci CI {gains} -> "
                           + ('her iki temeli GECIYOR' if beats_reg else 'temelleri guvenilir sekilde GECEMIYOR')),
            'beats_baselines_classification': bool(beats_cls), 'beats_baselines_regression': bool(beats_reg)}


def run_temporal(X, y_cls, y_log, y_raw, log=print):
    parts, info = temporal_channel_split(X)
    assert_disjoint(X, parts)
    res = {'split': info, 'sizes': {k: int(len(v)) for k, v in parts.items()},
           'prevalence': {k: float(y_cls[X.index.get_indexer(v)].mean()) for k, v in parts.items()}, 'feature_sets': {}}
    fitted_first = {}
    for fset in FEATURE_SETS:
        runs = []
        for seed in SEEDS:
            t0 = time.time()
            r = evaluate_split(X, y_cls, y_log, y_raw, parts, seed, fset, raw_target=(fset == 'full'), ci=(seed == SEEDS[0]))
            if seed == SEEDS[0]:
                fitted_first[fset] = (r.pop('fitted'), {k: r[k] for k in ('classification', 'regression_log')})
            else:
                r.pop('fitted')
            runs.append(r)
            log(f'temporal {fset} seed {seed}: {time.time() - t0:.0f} sn')
        tasks = ['classification', 'regression_log'] + (['regression_raw'] if fset == 'full' else [])
        s_test = {t: summarise([r[t] for r in runs]) for t in tasks}
        s_val = {t: summarise([r[t] for r in runs], key='val') for t in tasks}
        sel_c, sel_r = select(s_val['classification'], 'cls'), select(s_val['regression_log'], 'reg')
        res['feature_sets'][fset] = {'summary_test': s_test, 'summary_val': s_val, 'verdict': verdict(s_test, sel_c, sel_r, runs[0]),
                                     'runs': _strip(runs), 'params_selected': {t: {m: [r[t][m]['params'] for r in runs] for m in runs[0][t]} for t in tasks}}
        res['feature_sets'][fset]['_first'] = runs[0]
    return res, parts, fitted_first


def run_group_cv(X, y_cls, y_log, n_splits=5, seed=0, log=print):
    """Channel-wise CV (patient-wise analogue). Inner channel-disjoint validation for selection."""
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit
    groups = X['channel_id'].values
    splits = []
    for k, (trv, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, y_cls, groups)):
        inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + k)
        tr_i, va_i = next(inner.split(trv, y_cls[trv], groups[trv]))
        parts = {'train': X.index[trv[tr_i]], 'val': X.index[trv[va_i]], 'test': X.index[te]}
        assert_disjoint(X, parts)
        splits.append(parts)
    res = {'n_splits': n_splits, 'note': ('GroupKFold(kanal); her katta ic dogrulama kanal-ayrik %20; zaman sirasi karisik '
                                          '(kanal genellemesi olcer, zamansal kaymayi olcmez).'), 'feature_sets': {}}
    for fset in FEATURE_SETS:
        folds = []
        for k, parts in enumerate(splits):
            t0 = time.time()
            r = evaluate_split(X, y_cls, y_log, None, parts, seed, fset)
            r.pop('fitted')
            folds.append(r)
            log(f'group {fset} fold {k}: {time.time() - t0:.0f} sn')
        s_test = {t: summarise([f[t] for f in folds]) for t in ('classification', 'regression_log')}
        s_val = {t: summarise([f[t] for f in folds], key='val') for t in ('classification', 'regression_log')}
        res['feature_sets'][fset] = {
            'summary_test': s_test, 'summary_val': s_val,
            'selected_on_val': {'classifier': select(s_val['classification'], 'cls'), 'regressor': select(s_val['regression_log'], 'reg')},
            'folds': _strip(folds)}
    return res


def group_beats(group, fset):
    """Mean - sd of the validation-selected learned model > best baseline mean (both tasks)."""
    g = group['feature_sets'][fset]
    sc, sr = g['summary_test']['classification'], g['summary_test']['regression_log']
    c, r = g['selected_on_val']['classifier'], g['selected_on_val']['regressor']
    bc = max(sc[b]['pr_auc']['mean'] for b in BASELINES_CLS if b in sc)
    br = min(sr[b]['mae']['mean'] for b in BASELINES_REG if b in sr)
    return {'classification': bool(sc[c]['pr_auc']['mean'] - sc[c]['pr_auc']['sd'] > bc),
            'regression': bool(sr[r]['mae']['mean'] + sr[r]['mae']['sd'] < br),
            'detail': f"{c} PR-AUC {sc[c]['pr_auc']['mean']:.3f}±{sc[c]['pr_auc']['sd']:.3f} vs en iyi temel {bc:.3f}; "
                      f"{r} MAE {sr[r]['mae']['mean']:.3f}±{sr[r]['mae']['sd']:.3f} vs en iyi temel {br:.3f}"}


# --------------------------------------------------------------------------- decision bundle
def train_bundle(X, y_cls, y_log, parts, sel_cls, sel_reg, params, out_dir, meta, n_members=7, seed=0, fset=DECISION_FSET):
    """Bootstrap-by-channel ensemble of the validation-selected algorithm (content_only features), fitted on
    train+val; evaluated once on the untouched temporal test. Saved with sha256 in a model card."""
    import joblib
    cols = feature_cols(fset)
    leakage_check(cols)
    numeric = FEATURE_SETS[fset]
    fit_idx = parts['train'].append(parts['val'])
    Xf = X.loc[fit_idx]
    pos = X.index.get_indexer(fit_idx)
    yc, yl = y_cls[pos], y_log[pos]
    ch = Xf['channel_id'].values
    uniq = np.unique(ch)
    idx_by = {g: np.flatnonzero(ch == g) for g in uniq}
    rng = np.random.default_rng(seed)
    clfs, regs = [], []
    for b in range(n_members):
        pick = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        c = dict(classifier_grid(seed + b, numeric)[sel_cls])[params['cls']]
        r = dict(regressor_grid(seed + b, numeric)[sel_reg])[params['reg']]
        clfs.append(c.fit(Xf.iloc[pick][cols], yc[pick]))
        regs.append(r.fit(Xf.iloc[pick][cols], yl[pick]))
    Xt = X.loc[parts['test']]
    tp = X.index.get_indexer(parts['test'])
    pv = np.mean([m.predict_proba(X.loc[parts['val']][cols])[:, 1] for m in clfs], axis=0)
    thr = best_threshold(y_cls[X.index.get_indexer(parts['val'])], pv)   # in-sample for val; reported as such
    pt = np.mean([m.predict_proba(Xt[cols])[:, 1] for m in clfs], axis=0)
    rt = np.mean([m.predict(Xt[cols]) for m in regs], axis=0)
    test = {'classification': class_metrics(y_cls[tp], pt, thr), 'regression_log': reg_metrics(y_log[tp], rt),
            'regression_raw_scale': reg_metrics(np.expm1(y_log[tp]), np.expm1(rt))}
    support = {
        'n_rows': int(len(Xf)),
        'topic': Xf['topic'].value_counts().to_dict(), 'lang_group': Xf['lang_group'].value_counts().to_dict(),
        'category_group': Xf['category_group'].value_counts().to_dict(),
        'duration_seconds': Xf['duration_seconds'].astype(float).tolist(), 'hour_tsi': Xf['hour_tsi'].astype(int).tolist(),
        'vocabulary': sorted(set(w for t in Xf['title'].str.lower() for w in t.split())),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / 'bundle.joblib'
    joblib.dump({'classifiers': clfs, 'regressors': regs, 'feature_cols': cols, 'threshold': thr}, path, compress=3)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    card = dict(meta, **{'feature_set': fset, 'feature_cols': cols, 'classifier': sel_cls, 'regressor': sel_reg, 'params': params,
                         'members': n_members, 'uncertainty': 'kanal bazli bootstrap topluluk (uye sapmasi)',
                         'trained_on': 'temporal train+val', 'threshold_from': 'val (topluluk, orneklem ici)',
                         'test_metrics_temporal_channel_disjoint': test, 'bundle_sha256': sha, 'bundle_file': path.name,
                         'support': support, 'mode': 'shadow_only',
                         'time_independent': not (set(cols) & set(TIME_FEATURES)),
                         'operational_time': 'Yayin saati/gunu model girdisi degil; uretim saatleri (10/14/18 TSI) operasyonel zamanlamadir.'
                         if not (set(cols) & set(TIME_FEATURES)) else 'Model yayin saatini girdi olarak kullanir.'})
    (out_dir / 'model_card.json').write_text(json.dumps(card, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    return card


# --------------------------------------------------------------------------- EDA + figures
def _plt():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def md_table(df):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * len(cols)]
    lines += ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in df.itertuples(index=False)]
    return '\n'.join(lines)


def eda(raw, cleaned, X, y_cls, y_log, clean_log, checks, out_dir, threshold=THRESHOLD):
    out_dir = Path(out_dir)
    (out_dir / 'tables').mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(exist_ok=True)
    pd.DataFrame(clean_log).to_csv(out_dir / 'tables' / 'cleaning_log.csv', index=False)
    v = cleaned['h24_views'].astype(float)
    balance = pd.DataFrame([{'esik': t, 'pozitif': int((v >= t).sum()), 'negatif': int((v < t).sum()),
                             'pozitif_orani': round(float((v >= t).mean()), 4)} for t in (100, 500, 1000, 5000, 10000, 100000)])
    balance.to_csv(out_dir / 'tables' / 'class_balance.csv', index=False)
    desc = v.describe(percentiles=[.1, .25, .5, .75, .9, .99]).round(1)
    d = X.assign(log_views=y_log, success=y_cls)
    by = {}
    for col in ('topic', 'duration_bucket', 'lang_group', 'category_group', 'hour_tsi', 'weekday'):
        g = d.groupby(col).agg(n=('log_views', 'size'), median_views=('log_views', lambda s: float(np.expm1(s.median()))),
                               success_rate=('success', 'mean')).reset_index()
        g['median_views'] = g['median_views'].round(0)
        g['success_rate'] = g['success_rate'].round(3)
        g.to_csv(out_dir / 'tables' / f'by_{col}.csv', index=False)
        by[col] = g
    num = CONTENT_NUMERIC + CHANNEL_NUMERIC
    spear = d[num + ['log_views']].corr(method='spearman').round(3)
    spear.to_csv(out_dir / 'tables' / 'spearman.csv')
    missing = raw.isna().mean().round(4).rename('eksik_orani').reset_index().rename(columns={'index': 'kolon'})
    missing.to_csv(out_dir / 'tables' / 'missing_values.csv', index=False)
    info = {'rows_raw': int(len(raw)), 'rows_clean': int(len(cleaned)), 'channels': int(cleaned['channel_id'].nunique()),
            'videos_per_channel_max': int(cleaned['channel_id'].value_counts().max()),
            'published_range_utc': [str(cleaned['published_at'].min()), str(cleaned['published_at'].max())],
            'h24_views_describe': desc.to_dict(), 'threshold': threshold,
            'positive_rate': float(y_cls.mean()), 'class_balance_note': (
                'Dengeli' if 0.35 <= y_cls.mean() <= 0.65 else 'Dengesiz') + f' (pozitif orani {y_cls.mean():.3f})',
            'shorts_le_60s': int((cleaned['duration_seconds'] <= 60).sum()),
            'spearman_with_log_views': spear['log_views'].drop('log_views').sort_values(key=np.abs, ascending=False).to_dict(),
            'checks': checks}
    plt = _plt()
    if plt is not None:
        def save(fig, name):
            fig.tight_layout()
            fig.savefig(fig_dir / name, dpi=120)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(np.log10(v + 1), bins=40, color='#4C72B0')
        ax.axvline(math.log10(threshold + 1), color='#C44E52', ls='--', label=f'esik {threshold}')
        ax.set_xlabel('log10(h24 izlenme + 1)')
        ax.set_ylabel('video')
        ax.set_title(f'h24 izlenme dagilimi (n={len(v)})')
        ax.legend()
        save(fig, 'eda_target_hist.png')
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.bar(balance['esik'].astype(str), balance['pozitif_orani'], color='#55A868')
        ax.axhline(0.5, color='grey', lw=.8)
        ax.set_xlabel('mutlak esik (h24 izlenme >=)')
        ax.set_ylabel('pozitif orani')
        ax.set_title('Sinif dengesi / esik')
        save(fig, 'eda_class_balance.png')
        for col, name in (('topic', 'eda_by_topic.png'), ('duration_bucket', 'eda_by_duration.png'), ('lang_group', 'eda_by_language.png')):
            cats = list(by[col][col])
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.boxplot([d.loc[d[col] == c, 'log_views'] / math.log(10) for c in cats])
            ax.set_xticks(range(1, len(cats) + 1))
            ax.set_xticklabels([f'{c}\n(n={n})' for c, n in zip(cats, by[col]['n'])])
            ax.set_ylabel('log10(h24 izlenme + 1)')
            ax.set_title(f'h24 izlenme / {col}')
            plt.setp(ax.get_xticklabels(), fontsize=7)
            save(fig, name)
        h = by['hour_tsi']
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(h['hour_tsi'], h['n'], color='#BBBBBB', label='video sayisi')
        ax2 = ax.twinx()
        ax2.plot(h['hour_tsi'], h['success_rate'], 'o-', color='#C44E52', label=f'>= {threshold} orani')
        ax.set_xlabel('yayin saati (TSI)')
        ax.set_ylabel('video')
        ax2.set_ylabel('basari orani')
        for s in (10, 14, 18):
            ax.axvline(s, color='#4C72B0', ls=':', lw=1)
        ax.set_title('Yayin saati: temsil ve basari (mavi: uretim slotlari)')
        save(fig, 'eda_by_hour.png')
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(spear.values, cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_xticks(range(len(spear)))
        ax.set_yticks(range(len(spear)))
        ax.set_xticklabels(spear.columns, rotation=90, fontsize=7)
        ax.set_yticklabels(spear.index, fontsize=7)
        fig.colorbar(im)
        ax.set_title('Spearman korelasyonu')
        save(fig, 'eda_spearman.png')
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(d['log_subscribers'], d['log_views'], s=4, alpha=.4)
        ax.set_xlabel('log1p(abone)')
        ax.set_ylabel('log1p(h24 izlenme)')
        ax.set_title('Kanal buyuklugu vekili vs h24')
        save(fig, 'eda_subscribers_scatter.png')
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(cleaned['h24_age_hours'], bins=24, color='#8172B2')
        ax.set_xlabel('h24 olcum ani: yayindan sonra saat')
        ax.set_title('h24 olcum yasi (referans: publishedAt)')
        save(fig, 'eda_h24_age.png')
    return {'info': info, 'balance': balance, 'by': by, 'spearman': spear}


def perf_figures(temporal, group, out_dir, origin):
    plt = _plt()
    if plt is None:
        return
    fig_dir = Path(out_dir) / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    def bars(summary, cols, title, name):
        models = list(summary)
        fig, ax = plt.subplots(figsize=(11, 4.2))
        w = 0.8 / len(cols)
        for i, c in enumerate(cols):
            ax.bar(np.arange(len(models)) + i * w, [summary[m].get(c, {}).get('mean', 0) for m in models], w,
                   yerr=[summary[m].get(c, {}).get('sd', 0) for m in models], label=c)
        ax.set_xticks(np.arange(len(models)) + 0.4 - w / 2)
        ax.set_xticklabels(models, rotation=30, ha='right', fontsize=8)
        ax.legend(fontsize=8)
        ax.set_title(title + (' [SENTETIK]' if origin == 'synthetic' else ''))
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=120)
        plt.close(fig)
    if temporal:
        for fset, r in temporal['feature_sets'].items():
            bars(r['summary_test']['classification'], ['pr_auc', 'roc_auc', 'f1', 'balanced_accuracy', 'mcc'],
                 f'Siniflandirma test (zamansal+kanal ayrik, {fset})', f'perf_cls_temporal_{fset}.png')
            bars(r['summary_test']['regression_log'], ['mae', 'rmse', 'r2'], f'Regresyon log1p(h24) test ({fset})', f'perf_reg_temporal_{fset}.png')
            first = r['_first']['classification']
            models = list(first)
            cols = 4
            rows = math.ceil(len(models) / cols)
            fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 2.8 * rows))
            for ax, m in zip(np.ravel(axes), models):
                cm = np.array(first[m]['test']['confusion_matrix'])
                ax.imshow(cm, cmap='Blues')
                for i in range(2):
                    for j in range(2):
                        ax.text(j, i, cm[i, j], ha='center', va='center')
                ax.set_title(m, fontsize=8)
                ax.set_xticks([0, 1])
                ax.set_yticks([0, 1])
                ax.set_xlabel('tahmin', fontsize=7)
                ax.set_ylabel('gercek', fontsize=7)
            for ax in np.ravel(axes)[len(models):]:
                ax.axis('off')
            fig.suptitle(f'Karisiklik matrisleri (test, seed 0, {fset})')
            fig.tight_layout()
            fig.savefig(fig_dir / f'confusion_matrices_{fset}.png', dpi=120)
            plt.close(fig)
            from sklearn.metrics import precision_recall_curve, roc_curve
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
            yt = r['_y_test']
            for m in models:
                p = first[m]['_p_test']
                fpr, tpr, _ = roc_curve(yt, p)
                pr, rc, _ = precision_recall_curve(yt, p)
                a1.plot(fpr, tpr, lw=1, label=m)
                a2.plot(rc, pr, lw=1, label=m)
            a1.plot([0, 1], [0, 1], 'k:', lw=.8)
            a1.set_title('ROC (test)')
            a2.set_title('Precision-Recall (test)')
            a1.legend(fontsize=6)
            fig.tight_layout()
            fig.savefig(fig_dir / f'roc_pr_{fset}.png', dpi=120)
            plt.close(fig)
    if group:
        for fset, g in group['feature_sets'].items():
            bars(g['summary_test']['classification'], ['pr_auc', 'roc_auc', 'f1', 'balanced_accuracy', 'mcc'],
                 f'Siniflandirma: kanal bazli 5 katli CV ({fset})', f'perf_cls_groupcv_{fset}.png')
            bars(g['summary_test']['regression_log'], ['mae', 'rmse', 'r2'], f'Regresyon: kanal bazli 5 katli CV ({fset})', f'perf_reg_groupcv_{fset}.png')


CLS_COLS = ['accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1', 'macro_f1', 'roc_auc', 'pr_auc', 'mcc', 'brier', 'fit_seconds']
REG_COLS = ['mae', 'rmse', 'r2', 'medae', 'fit_seconds']
LOWER_BETTER = {'brier', 'mae', 'rmse', 'medae', 'fit_seconds'}


def perf_table(summary, cols):
    rows = []
    for name, s in summary.items():
        row = {'model': name}
        for c in cols:
            v = s.get(c)
            row[c] = f"{v['mean']:.3f} ± {v['sd']:.3f}" if v else 'n/a'
        rows.append(row)
    return pd.DataFrame(rows)


def winners(summary, cols):
    out = {}
    for c in cols:
        vals = {n: s[c]['mean'] for n, s in summary.items() if s.get(c)}
        if vals:
            out[c] = (min if c in LOWER_BETTER else max)(vals, key=vals.get)
    return out


# --------------------------------------------------------------------------- orchestration
def _code_version():
    try:
        return dm._code_version()
    except Exception:  # noqa: BLE001
        return None


def load_data(source, db_path=DB, registry=None):
    if source == 'real':
        raw = extract(db_path, registry)
    else:
        raw = make_synthetic()
    cleaned, log, checks = clean(raw)
    X = features(cleaned)
    y_cls, y_log, y_raw = targets(cleaned)
    return raw, cleaned, X, y_cls, y_log, y_raw, log, checks


def expires_at(cleaned):
    first = _ts(cleaned['discovered_at']).min()
    return (first + pd.Timedelta(days=RETENTION_DAYS)).isoformat()


def _jsave(obj, path):
    Path(path).write_text(json.dumps(_strip(obj), indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def run(source='real', out_dir=None, steps=ALL_STEPS, db_path=DB, registry=None, log=print):
    if source == 'real':
        require_academic_allowed('37_real_dm', registry)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out_dir = Path(out_dir) if out_dir else EXPERIMENTS / f'real_dm_{stamp}{"_synthetic" if source == "synthetic" else ""}'
    out_dir.mkdir(parents=True, exist_ok=True)
    raw, cleaned, X, y_cls, y_log, y_raw, clog, checks = load_data(source, db_path, registry)
    origin = cleaned.attrs['data_origin']
    data_sha = hashlib.sha256(pd.util.hash_pandas_object(cleaned[['video_id', 'h24_views']], index=False).values.tobytes()).hexdigest()
    meta = {'data_origin': origin, 'data_sha256': data_sha, 'code_version': _code_version(),
            'WARNING': 'SENTETIK VERI: yontem dogrulamasidir, gercek performans DEGILDIR.' if origin == 'synthetic' else None,
            'expires_at': expires_at(cleaned) if origin != 'synthetic' else None,
            'academic_policy': academic_policy(registry) if origin != 'synthetic' else None,
            'threshold': THRESHOLD, 'xgboost': 'kurulu' if _xgb() else 'KURULU DEGIL (kurulum onay ister)'}
    _jsave(meta, out_dir / 'meta.json')
    results = {}
    if 'eda' in steps:
        t0 = time.time()
        e = eda(raw, cleaned, X, y_cls, y_log, clog, checks, out_dir)
        _jsave(e['info'], out_dir / 'step_eda.json')
        log(f'eda: {time.time() - t0:.0f} sn')
    if 'temporal' in steps:
        t0 = time.time()
        temporal, parts, fitted = run_temporal(X, y_cls, y_log, y_raw, log)
        for fset, r in temporal['feature_sets'].items():
            r['_y_test'] = y_cls[X.index.get_indexer(parts['test'])]
        perf_figures(temporal, None, out_dir, origin)
        _jsave(temporal, out_dir / 'step_temporal.json')
        log(f'temporal: {time.time() - t0:.0f} sn')
    if 'group' in steps:
        t0 = time.time()
        group = run_group_cv(X, y_cls, y_log, log=log)
        perf_figures(None, group, out_dir, origin)
        _jsave(group, out_dir / 'step_group.json')
        log(f'group: {time.time() - t0:.0f} sn')
    if 'final' in steps:
        t0 = time.time()
        temporal = json.loads((out_dir / 'step_temporal.json').read_text(encoding='utf-8'))
        group = json.loads((out_dir / 'step_group.json').read_text(encoding='utf-8')) if (out_dir / 'step_group.json').exists() else None
        parts, _ = temporal_channel_split(X)
        co = temporal['feature_sets'][DECISION_FSET]
        sel_c, sel_r = select(co['summary_val']['classification'], 'cls'), select(co['summary_val']['regression_log'], 'reg')
        params = {'cls': co['params_selected']['classification'][sel_c][0], 'reg': co['params_selected']['regression_log'][sel_r][0]}
        vfull = temporal['feature_sets']['full']['verdict']
        vco = co['verdict']
        group_detail = {f: group_beats(group, f) for f in group['feature_sets']} if group else None
        group_ok = bool(group_detail[DECISION_FSET]['classification'] and group_detail[DECISION_FSET]['regression']) if group else None
        eligible = bool(origin != 'synthetic' and vco['beats_baselines_classification'] and vco['beats_baselines_regression'] and group_ok)
        meta_card = dict(meta, **{'verdict_content_only': vco, 'verdict_decision_set': vco, 'decision_feature_set': DECISION_FSET, 'verdict_full': vfull, 'group_cv_beats_baselines': group_ok, 'group_cv_detail': group_detail,
                                  'eligible_for_activation_request': eligible,
                                  'activation': 'YOK: yalniz golge mod. Aktif kullanim ayri kullanici onayi ister.',
                                  'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds')})
        card = train_bundle(X, y_cls, y_log, parts, sel_c, sel_r, params, out_dir / 'decision_model', meta_card)
        write_readme(out_dir, meta, temporal, group, card)
        log(f'final: {time.time() - t0:.0f} sn')
        results['card'] = card
    return out_dir, results


def write_readme(out_dir, meta, temporal, group, card):
    out_dir = Path(out_dir)
    eda_info = json.loads((out_dir / 'step_eda.json').read_text(encoding='utf-8')) if (out_dir / 'step_eda.json').exists() else {}
    origin = meta['data_origin']
    md = [f"# Gercek veri DM deneyi ({'SENTETIK' if origin == 'synthetic' else 'kendi toplayici verimiz, akademik izin'})", '']
    if meta.get('WARNING'):
        md += [f"**{meta['WARNING']}**", '']
    else:
        md += ['Kapsam: yerel akademik ders deneyi (kullanici onayi 17 Ara 2026). Resmi YouTube izni DEGILDIR; politika riski devam eder. '
               f"Ciktilar {meta.get('expires_at')} tarihinde (toplayici 30 gun saklama) silinmelidir. Veri paylasilmaz.", '']
    if eda_info:
        c = eda_info.get('checks', {})
        md += ['## Veri ve temizlik', '',
               f"- Ham video: {eda_info['rows_raw']}, temiz (h24 etiketli): {eda_info['rows_clean']}, kanal: {eda_info['channels']}, "
               f"yayin araligi: {eda_info['published_range_utc'][0]} .. {eda_info['published_range_utc'][1]}",
               f"- h24 referansi: **{c.get('h24_reference')}**; olcum yasi {c.get('h24_age_hours')}; azami referans sapmasi {c.get('h24_reference_max_deviation_hours')} sa.",
               f"- Sinif dengesi (>= {meta['threshold']}): {eda_info['class_balance_note']}. Ayrinti: tables/class_balance.csv",
               f"- t0 > h24 (monoton olmayan) satir: {c.get('non_monotonic_t0_gt_h24')} (tutuldu, isaretlendi).",
               f"- Kanal abone olcumu yayindan sonra (medyan) {c.get('channel_snapshot_lag_hours', {}).get('median', 0):.1f} sa: {c.get('channel_snapshot_note')}",
               '- Temizlik adimlari: tables/cleaning_log.csv. EDA: figures/eda_*.png, tables/by_*.csv, tables/spearman.csv.', '']
    md += ['## Ozellikler (yalniz yayin oncesi bilinen)', '',
           f"- full: {', '.join(FEATURE_SETS['full'] + CATEGORICAL)} + baslik TF-IDF",
           '- content_only: full eksi kanal buyuklugu (yayin saati dahil; karsilastirma icin)',
           '- content_no_time: content_only eksi yayin saati (hour_sin/cos); KARAR MODELI bu seti kullanir, saat operasyoneldir.',
           '- Kullanilmayan: t0/h24 izlenme, begeni, yorum, kesif zamani, sorgu, kanal toplam izlenme, haftanin gunu (temsil yok).', '']
    if temporal:
        info = temporal['split']
        md += ['## Dogrulama 1: zamansal + kanal ayrik', '', f"Zaman araliklari (UTC): {info.get('ranges_utc')}", '',
               f"Boyutlar {temporal['sizes']}, pozitif oranlari {({k: round(v, 3) for k, v in temporal['prevalence'].items()})}. "
               f"Bosluk {info['gap_hours']} sa, onceki bolumun sonundan kesildi (bosluk icin cikarilan: {info.get('purged_for_gap')}; "
               "24 sa embargo veri suresi ~3 gun oldugu icin uygulanamadi; sinirlama). "
               f"Egitimde gorulen kanallarin satirlari cikarildi: {info['channel_overlap_removed']}. Tohumlar {list(SEEDS)}; secim yalniz validation.", '']
        for fset, r in temporal['feature_sets'].items():
            st = r['summary_test']
            md += [f'### Ozellik seti: {fset}', '', '**Siniflandirma (test, ortalama ± sd, 3 tohum)**', '',
                   md_table(perf_table(st['classification'], CLS_COLS)), '',
                   'Metrige gore en iyi: ' + ', '.join(f'{k}: {v}' for k, v in winners(st['classification'], CLS_COLS).items()), '',
                   '**Regresyon log1p(h24) (test)**', '', md_table(perf_table(st['regression_log'], REG_COLS)), '',
                   'Metrige gore en iyi: ' + ', '.join(f'{k}: {v}' for k, v in winners(st['regression_log'], REG_COLS).items()), '']
            if 'regression_raw' in st:
                md += ['**Regresyon ham h24 izlenme (test; agir kuyruk, R2 uc degerlere duyarli)**', '',
                       md_table(perf_table(st['regression_raw'], REG_COLS)), '']
            v = r['verdict']
            md += [f"Karar ({fset}): {v['classification']}; {v['regression']}", '']
    if group:
        md += ['## Dogrulama 2: kanal bazli 5 katli CV (hasta bazli ayrim benzeri)', '', group['note'], '']
        for fset, g in group['feature_sets'].items():
            gs = g['summary_test']
            md += [f'### Ozellik seti: {fset}', '', md_table(perf_table(gs['classification'], CLS_COLS)), '',
                   'Metrige gore en iyi: ' + ', '.join(f'{k}: {v}' for k, v in winners(gs['classification'], CLS_COLS).items()), '',
                   md_table(perf_table(gs['regression_log'], REG_COLS)), '',
                   'Metrige gore en iyi: ' + ', '.join(f'{k}: {v}' for k, v in winners(gs['regression_log'], REG_COLS).items()), '',
                   f"Validation secimi: {g['selected_on_val']}. Temel model karsilastirmasi: {group_beats(group, fset)['detail']}", '']
    if card:
        t = card['test_metrics_temporal_channel_disjoint']
        md += ['## Karar modeli (golge mod)', '',
               f"- Algoritma: {card['classifier']} {card['params']['cls']} + {card['regressor']} {card['params']['reg']} "
               f"({card['feature_set']}, validation secimi), {card['members']} uyeli kanal-bootstrap toplulugu, train+val ile egitildi.",
               f"- Zaman: {card.get('operational_time')}",
               '- fit_seconds: ayni bolunmede grid egitim+secim suresi (sn, CPU).',
               f"- Test: PR-AUC {t['classification']['pr_auc']:.3f}, ROC-AUC {t['classification']['roc_auc']:.3f}, F1 {t['classification']['f1']:.3f}, "
               f"MCC {t['classification']['mcc']:.3f}; MAE(log) {t['regression_log']['mae']:.3f}, R2 {t['regression_log']['r2']:.3f}",
               f"- Kanal CV temel karsilastirmasi ({card['feature_set']}): {(card.get('group_cv_detail') or {}).get(card['feature_set'])}",
               f"- Aktivasyon talebine uygun mu: **{card['eligible_for_activation_request']}** (on-tanimli kural: zamansal testte CI alt siniri "
               've MAE kazanc CI temelleri gecmeli + kanal CV ortalama-sd en iyi temelden yuksek).',
               f"- {card['activation']}", '']
    md += ['## Politika nedeniyle / kapsam disi yapilmayan deneyler', '']
    md += [f"- {r['deney']}: {r['neden']}" for r in NOT_DONE]
    md += ['', '## Sinirlamalar', '',
           '- Veri ~3 gunluk; kesif ornekleme yanliligi (arama sorgulari, ~12 sa'"'"'lik toplama araligi) yayin saati etkisini karistirabilir.',
           '- h24 olcumu 18-30 sa penceresinde; yasa gore normalize edilmedi.',
           '- Kanal buyuklugu vekili bazen yayindan sonra olculdu; karar modeli kullanmaz.',
           '- Sonuclar bu orneklem icindir; genelleme iddiasi yoktur.']
    (out_dir / 'README.md').write_text('\n'.join(md), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description='Kendi toplayici verimizle akademik DM deneyi (yerel, golge mod)')
    p.add_argument('--source', choices=('real', 'synthetic'), default='real')
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--steps', default=','.join(ALL_STEPS), help='virgulle: eda,temporal,group,final')
    p.add_argument('--no-heavy-lock', action='store_true', help='Yalniz test/VM: agir is kilidini alma')
    args = p.parse_args()
    steps = tuple(s.strip() for s in args.steps.split(',') if s.strip())
    bad = set(steps) - set(ALL_STEPS)
    if bad:
        p.error(f'bilinmeyen adim: {bad}')
    try:
        if args.no_heavy_lock:
            out, _ = run(args.source, args.out, steps)
        else:
            bench = _load('dm_bench_lock', '33_dm_benchmark.py')
            with bench.HeavyWork(what='real_dm'):
                out, _ = run(args.source, args.out, steps)
    except DataSourceError as exc:
        print('ENGELLENDI:', exc)
        return 2
    print('Cikti:', out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
