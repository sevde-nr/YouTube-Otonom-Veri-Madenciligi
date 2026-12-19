"""Data-mining decision core (Stage 2): features, leakage guard, temporal split, labels,
model comparison with baselines, calibration, topic discovery and Thompson-Sampling decisions.

Data sources:
  * 'synthetic'   : generated here for METHOD DEVELOPMENT ONLY. Results are never real performance.
  * 'prospective' : export of 20_prospective_collector.py. Allowed only when its manifest says
                    derived_metrics_allowed=true (YouTube derived-metrics amendment accepted).
Legacy (Oct 2026) data is refused: it is past the 30-day storage limit.

Every experiment writes outputs/experiments/<id>/ with config, data hash, code version and metrics;
the data_origin field is always present so synthetic results cannot be mistaken for real ones.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / 'outputs' / 'experiments'
HORIZON_PREFIXES = ('t0_', 'h24_', 'h72_', 'h168_')
# Columns that are only known after publication or are artefacts of sampling: never features.
FORBIDDEN = {'age_at_discovery_hours', 'discovered_at', 'run_id', 'query', 'last_updated', 'video_id',
             'channel_view_count', 'channel_video_count', 'target_views', 'label'}
NUMERIC = ['duration_seconds', 'log_subscribers', 'subscribers_hidden', 'hour_sin', 'hour_cos',
           'title_chars', 'title_words', 'title_has_number', 'title_has_question', 'title_caps_ratio',
           'n_tags', 'has_description', 'has_caption']
CATEGORICAL = ['topic', 'weekday', 'duration_bucket']
TEXT = 'title'
DURATION_BUCKETS = [(0, 15, '0-15'), (15, 30, '15-30'), (30, 45, '30-45'), (45, 60, '45-60'), (60, 10**6, '60+')]
SYNTHETIC_TOPICS = {
    'Space': ['planet', 'galaxy', 'nasa', 'orbit', 'star', 'moon', 'astronaut', 'telescope'],
    'Science': ['atom', 'cell', 'energy', 'physics', 'chemistry', 'experiment', 'molecule', 'gene'],
    'Technology': ['robot', 'chip', 'battery', 'gadget', 'drone', 'phone', 'engineer', 'gps'],
    'Artificial Intelligence': ['ai', 'neural', 'model', 'learning', 'chatbot', 'algorithm', 'data', 'vision'],
    'Geography': ['country', 'river', 'mountain', 'map', 'ocean', 'desert', 'island', 'border'],
    'General Knowledge': ['fact', 'history', 'record', 'animal', 'human', 'world', 'myth', 'number'],
}


# Domain stop words reused from the team's earlier topic-discovery scripts (20_dynamic_topic_discovery_v2.py):
# generic Shorts/clickbait vocabulary that otherwise dominates every cluster.
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS  # noqa: E402
TOPIC_STOP_WORDS = sorted(set(ENGLISH_STOP_WORDS) | set(
    'short shorts viral trending video videos facts fact amazing interesting mind blowing explained explain did know '
    'subscribe channel follow instagram youtube tiktok watch like share comment hashtags educational education best '
    'top new copyright disclaimer fair use rights reserved official credit credits don didn'.split()))


class ComplianceError(RuntimeError):
    pass


class LeakageError(ValueError):
    pass


# --------------------------------------------------------------------------- data
def make_synthetic(n=4000, seed=0, signal=1.0, start=None):
    """Synthetic prospective-export-like data. signal=0 gives labels independent of features."""
    rng = np.random.default_rng(seed)
    start = start or datetime(2027, 1, 1, tzinfo=timezone.utc)
    topics = list(SYNTHETIC_TOPICS)
    topic_effect = dict(zip(topics, [0.5, 0.1, 0.3, 0.6, -0.2, 0.0]))
    n_channels = max(20, n // 15)
    channel_logsubs = rng.normal(8.0, 2.0, n_channels).clip(2, 16)
    rows = []
    for i in range(n):
        topic = topics[rng.integers(len(topics))]
        ch = int(rng.integers(n_channels))
        published = start + timedelta(hours=float(rng.uniform(0, 24 * 120)))
        duration = int(rng.choice([rng.integers(8, 30), rng.integers(30, 60), rng.integers(60, 180)], p=[0.45, 0.4, 0.15]))
        words = list(rng.choice(SYNTHETIC_TOPICS[topic], size=int(rng.integers(3, 7))))
        if rng.random() < 0.3:
            words.insert(0, str(int(rng.integers(2, 20))))
        title = ' '.join(words) + ('?' if rng.random() < 0.2 else '')
        hour = published.hour
        latent = (topic_effect[topic] + 0.35 * (channel_logsubs[ch] - 8) - 0.012 * max(0, duration - 40)
                  + 0.4 * math.cos((hour - 17) / 24 * 2 * math.pi) + 0.3 * title[0].isdigit())
        log_views_168 = 6.0 + signal * latent + rng.normal(0, 1.0)
        views_168 = int(math.expm1(max(0.0, log_views_168)))
        rows.append({
            'video_id': f'syn{i:06d}', 'channel_id': f'ch{ch:04d}', 'published_at': published.isoformat(),
            'topic': topic, 'title': title, 'tags_json': json.dumps(words[:int(rng.integers(0, 5))]),
            'duration_seconds': duration, 'has_description': int(rng.random() < 0.8),
            'caption': 'true' if rng.random() < 0.1 else 'false',
            'channel_subscribers': int(math.expm1(channel_logsubs[ch])), 'channel_subscribers_hidden': 0,
            'age_at_discovery_hours': float(rng.uniform(0, 20)),
            't0_views': int(views_168 * 0.05), 'h24_views': int(views_168 * 0.4),
            'h72_views': int(views_168 * 0.8), 'h168_views': views_168,
        })
    df = pd.DataFrame(rows).sort_values('published_at').reset_index(drop=True)
    df.attrs['data_origin'] = 'synthetic'
    return df


def load_prospective(csv_path, manifest_path):
    """Load a collector export; refuses data whose derived use is not permitted."""
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if manifest.get('derived_metrics_allowed') is not True:
        raise ComplianceError('Bu disa aktarim icin derived_metrics_allowed=false: YouTube ek politikasi kabul '
                              'edilmeden model egitimi / turetilmis metrik uretilemez.')
    expires = datetime.fromisoformat(manifest['expires_at'].replace('Z', '+00:00'))
    if expires <= datetime.now(timezone.utc):
        raise ComplianceError('Disa aktarimin saklama suresi dolmus; kullanilamaz.')
    data = Path(csv_path).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest['sha256']:
        raise ComplianceError('Disa aktarim SHA256 manifest ile uyusmuyor.')
    df = pd.read_csv(csv_path)
    df.attrs['data_origin'] = 'prospective'
    df.attrs['expires_at'] = manifest['expires_at']
    return df


# --------------------------------------------------------------------------- features
def duration_bucket(seconds):
    for low, high, name in DURATION_BUCKETS:
        if low <= seconds < high:
            return name
    return 'unknown'


def build_features(df):
    """Pre-publication features only. Returns a new frame; raw horizon columns are not copied."""
    published = pd.to_datetime(df['published_at'], utc=True)
    title = df['title'].fillna('').astype(str)
    hour = published.dt.hour + published.dt.minute / 60
    tags = df.get('tags_json', pd.Series(['[]'] * len(df))).fillna('[]')
    out = pd.DataFrame({
        'published_at': published,
        'channel_id': df['channel_id'].astype(str),
        'topic': df['topic'].astype(str),
        'title': title,
        'duration_seconds': df['duration_seconds'].astype(float),
        'duration_bucket': df['duration_seconds'].map(duration_bucket),
        'log_subscribers': np.log1p(pd.to_numeric(df.get('channel_subscribers'), errors='coerce').fillna(0).clip(lower=0)),
        'subscribers_hidden': pd.to_numeric(df.get('channel_subscribers_hidden', 0), errors='coerce').fillna(0),
        'hour_sin': np.sin(2 * np.pi * hour / 24), 'hour_cos': np.cos(2 * np.pi * hour / 24),
        'weekday': published.dt.weekday.astype(str),
        'title_chars': title.str.len(), 'title_words': title.str.split().str.len().fillna(0),
        'title_has_number': title.str.contains(r'\d').astype(int),
        'title_has_question': title.str.contains(r'\?').astype(int),
        'title_caps_ratio': title.map(lambda t: sum(c.isupper() for c in t) / max(1, sum(c.isalpha() for c in t))),
        'n_tags': tags.map(lambda s: len(json.loads(s)) if isinstance(s, str) and s.startswith('[') else 0),
        'has_description': pd.to_numeric(df.get('has_description', 0), errors='coerce').fillna(0),
        'has_caption': (df.get('caption', 'false').astype(str).str.lower() == 'true').astype(int),
    }, index=df.index)
    return out


def leakage_check(columns):
    bad = sorted(c for c in columns if c in FORBIDDEN or c.startswith(HORIZON_PREFIXES) or 'views' in c)
    if bad:
        raise LeakageError(f'Yayin sonrasi / sizinti riskli ozellik: {bad}')
    return True


# --------------------------------------------------------------------------- split & labels
def temporal_split(df, fractions=(0.6, 0.2, 0.2), embargo_hours=168, time_col='published_at'):
    """Chronological train/val/test with an embargo (label horizon) between consecutive parts."""
    if not math.isclose(sum(fractions), 1.0):
        raise ValueError('fractions toplami 1 olmali')
    t = pd.to_datetime(df[time_col], utc=True)
    order = t.sort_values().index
    n = len(order)
    a, b = int(n * fractions[0]), int(n * (fractions[0] + fractions[1]))
    train_idx, val_idx, test_idx = order[:a], order[a:b], order[b:]
    gap = pd.Timedelta(hours=embargo_hours)
    val_idx = val_idx[t[val_idx] >= t[train_idx].max() + gap]
    test_idx = test_idx[t[test_idx] >= t[val_idx].max() + gap] if len(val_idx) else test_idx
    parts = {'train': df.loc[train_idx], 'val': df.loc[val_idx], 'test': df.loc[test_idx]}
    if min(len(p) for p in parts.values()) == 0:
        raise ValueError('Embargo sonrasi bos bolum: veri suresi yetersiz.')
    return parts


def fit_label_thresholds(train, quantile=0.8, strata=3, horizon='h168_views'):
    """Viral = top (1-quantile) of log views at a FIXED horizon within channel-size strata; fit on train only."""
    logsubs = np.log1p(train['channel_subscribers'].clip(lower=0))
    edges = np.unique(np.quantile(logsubs, np.linspace(0, 1, strata + 1)[1:-1]))
    bins = np.digitize(logsubs, edges)
    logv = np.log1p(train[horizon].clip(lower=0))
    thresholds = {int(b): float(np.quantile(logv[bins == b], quantile)) for b in np.unique(bins)}
    return {'edges': edges.tolist(), 'thresholds': thresholds, 'quantile': quantile, 'horizon': horizon}


def apply_labels(df, spec):
    bins = np.digitize(np.log1p(df['channel_subscribers'].clip(lower=0)), spec['edges'])
    logv = np.log1p(df[spec['horizon']].clip(lower=0))
    thr = np.array([spec['thresholds'].get(int(b), np.inf) for b in bins])
    keep = df[spec['horizon']].notna()
    return pd.Series(np.where(keep, (logv > thr).astype(int), -1), index=df.index)


# --------------------------------------------------------------------------- models
def preprocessor(text=True):
    parts = [('num', StandardScaler(), NUMERIC),
             ('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL)]
    if text:
        parts.append(('txt', TfidfVectorizer(min_df=3, max_features=500, ngram_range=(1, 2)), TEXT))
    return ColumnTransformer(parts, sparse_threshold=0.0)


def candidate_models(seed):
    return {
        'dummy_prior': Pipeline([('pre', preprocessor(False)), ('m', DummyClassifier(strategy='prior'))]),
        'logreg': Pipeline([('pre', preprocessor()), ('m', LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced'))]),
        'random_forest': Pipeline([('pre', preprocessor()), ('m', RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight='balanced_subsample', n_jobs=-1, random_state=seed))]),
        'hist_gb': Pipeline([('pre', preprocessor(False)), ('m', HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, early_stopping=False, random_state=seed))]),
    }


class TopicSizeRateBaseline:
    """Heuristic baseline: train-set viral rate per (topic, duration bucket), backed off to the topic and the prior."""

    def fit(self, X, y):
        d = X[['topic', 'duration_bucket']].assign(y=np.asarray(y))
        self.prior = float(d['y'].mean())
        self.topic = d.groupby('topic')['y'].mean().to_dict()
        g = d.groupby(['topic', 'duration_bucket'])['y'].agg(['mean', 'count'])
        self.cell = {k: (m, c) for k, (m, c) in g.iterrows()}
        return self

    def predict_proba(self, X):
        p = []
        for t, b in zip(X['topic'], X['duration_bucket']):
            base = self.topic.get(t, self.prior)
            m, c = self.cell.get((t, b), (base, 0))
            p.append((m * c + base * 20) / (c + 20))  # shrinkage towards topic rate
        p = np.array(p)
        return np.column_stack([1 - p, p])


def metrics(y, p, k_frac=0.1):
    y, p = np.asarray(y), np.asarray(p)
    k = max(1, int(len(y) * k_frac))
    top = np.argsort(-p, kind='stable')[:k]
    return {'n': int(len(y)), 'prevalence': float(y.mean()), 'pr_auc': float(average_precision_score(y, p)),
            'roc_auc': float(roc_auc_score(y, p)) if len(set(y)) > 1 else None,
            'brier': float(brier_score_loss(y, p)), f'precision_at_{int(k_frac * 100)}pct': float(y[top].mean())}


def channel_bootstrap_ci(y, p, groups, metric=average_precision_score, n_boot=300, seed=0):
    """95% CI by resampling channels (videos of one channel are not independent)."""
    rng = np.random.default_rng(seed)
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    stats = []
    for _ in range(n_boot):
        pick = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        if len(set(y[pick])) < 2:
            continue
        stats.append(metric(y[pick], p[pick]))
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))] if stats else [None, None]


class IsotonicCalibrator:
    def fit(self, p, y):
        self.iso = IsotonicRegression(out_of_bounds='clip', y_min=1e-4, y_max=1 - 1e-4).fit(p, y)
        return self

    def transform(self, p):
        return self.iso.predict(p)


def run_experiment(raw, seed=0, quantile=0.8, embargo_hours=168, out_dir=None, note=''):
    origin = raw.attrs.get('data_origin')
    if origin not in ('synthetic', 'prospective'):
        raise ComplianceError('Veri kaynagi bilinmiyor; yalniz synthetic veya onayli prospective veri kullanilir.')
    parts = temporal_split(raw, embargo_hours=embargo_hours)
    spec = fit_label_thresholds(parts['train'], quantile=quantile)
    data = {}
    for name, part in parts.items():
        y = apply_labels(part, spec)
        X = build_features(part)
        mask = y >= 0
        data[name] = (X[mask], y[mask])
    feature_cols = NUMERIC + CATEGORICAL + [TEXT]
    leakage_check(feature_cols)
    shared = set(data['train'][0]['channel_id']) & set(data['test'][0]['channel_id'])
    results, fitted = {}, {}
    Xtr, ytr = data['train']
    for name, model in candidate_models(seed).items():
        model.fit(Xtr[feature_cols], ytr)
        fitted[name] = model
        results[name] = {'val': metrics(data['val'][1], model.predict_proba(data['val'][0][feature_cols])[:, 1])}
    base = TopicSizeRateBaseline().fit(Xtr, ytr)
    fitted['topic_rate_baseline'] = base
    results['topic_rate_baseline'] = {'val': metrics(data['val'][1], base.predict_proba(data['val'][0])[:, 1])}
    learned = [m for m in results if m not in ('dummy_prior', 'topic_rate_baseline')]
    best = max(learned, key=lambda m: results[m]['val']['pr_auc'])   # selection on validation only
    Xv, yv = data['val']
    Xt, yt = data['test']

    def proba(name, X):
        cols = X if name == 'topic_rate_baseline' else X[feature_cols]
        return fitted[name].predict_proba(cols)[:, 1]

    calibrator = IsotonicCalibrator().fit(proba(best, Xv), yv)
    for name in results:  # test evaluated once per model, after selection is fixed
        p = proba(name, Xt)
        results[name]['test'] = metrics(yt, p)
        results[name]['test']['pr_auc_ci95_channel_bootstrap'] = channel_bootstrap_ci(yt, p, Xt['channel_id'], seed=seed)
    p_cal = calibrator.transform(proba(best, Xt))
    results[best]['test_calibrated'] = metrics(yt, p_cal)
    report = {
        'data_origin': origin,
        'WARNING': 'SENTETIK VERI: sonuclar yontem dogrulamasidir, gercek performans DEGILDIR.' if origin == 'synthetic' else None,
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'seed': seed, 'note': note,
        'code_version': _code_version(), 'data_sha256': hashlib.sha256(
            pd.util.hash_pandas_object(raw, index=False).values.tobytes()).hexdigest(),
        'label': {'definition': f'top {round((1 - quantile) * 100)}% log({spec["horizon"]}) within channel-size strata (train-fitted)',
                  **{k: v for k, v in spec.items() if k != 'thresholds'},
                  'thresholds': {str(k): v for k, v in spec['thresholds'].items()}},
        'split': {k: int(len(v[1])) for k, v in data.items()}, 'embargo_hours': embargo_hours,
        'channels_shared_train_test': len(shared), 'features': feature_cols,
        'selected_model': best, 'selection_metric': 'val pr_auc', 'calibration': 'isotonic on val', 'results': results,
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report, fitted, calibrator


def _code_version():
    try:
        out = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or 'unknown'
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


# --------------------------------------------------------------------------- topic discovery
def discover_topics(titles, k_values=(4, 6, 8), seed=0, top_terms=8):
    """TF-IDF -> NMF topics (interpretable, non-negative); KMeans silhouette reported only for comparison."""
    vec = TfidfVectorizer(min_df=2, stop_words=TOPIC_STOP_WORDS, max_features=2000)
    X = vec.fit_transform(list(titles))
    terms = np.array(vec.get_feature_names_out())
    runs = []
    for k in k_values:
        nmf = NMF(n_components=k, init='nndsvda', random_state=seed, max_iter=500)
        W = nmf.fit_transform(X)
        H = nmf.components_
        top = [terms[np.argsort(-row)[:top_terms]].tolist() for row in H]
        overlap = np.mean([len(set(a) & set(b)) / top_terms for i, a in enumerate(top) for b in top[i + 1:]]) if k > 1 else 0
        km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(X)
        sil = float(silhouette_score(X, km.labels_, sample_size=min(2000, X.shape[0]), random_state=seed))
        runs.append({'k': k, 'reconstruction_err': float(nmf.reconstruction_err_), 'mean_top_term_overlap': float(overlap),
                     'kmeans_silhouette': sil, 'topics': top, 'assignments': W.argmax(axis=1).tolist()})
    # prefer distinct topics: lowest top-term overlap, ties -> lower reconstruction error
    best = min(runs, key=lambda r: (round(r['mean_top_term_overlap'], 3), r['reconstruction_err']))
    return {'selected_k': best['k'], 'runs': [{k: v for k, v in r.items() if k != 'assignments'} for r in runs],
            'assignments': best['assignments'], 'topics': best['topics']}


# --------------------------------------------------------------------------- decision
class ThompsonDecider:
    """Beta-Bernoulli Thompson Sampling over content arms (topic, duration bucket, hour bucket).

    Prior mean comes from the (calibrated) model; prior_strength = pseudo-observations, so own-channel
    outcomes gradually override the model. Success = own video beats the own-channel threshold.
    """

    def __init__(self, arms, prior_means, prior_strength=10.0, seed=0):
        self.arms = [tuple(a) for a in arms]
        self.state = {}
        for arm, mean in zip(self.arms, prior_means):
            m = float(np.clip(mean, 1e-3, 1 - 1e-3))
            self.state[arm] = [m * prior_strength, (1 - m) * prior_strength]
        self.rng = np.random.default_rng(seed)

    def decide(self):
        samples = {arm: float(self.rng.beta(a, b)) for arm, (a, b) in self.state.items()}
        arm = max(samples, key=samples.get)
        a, b = self.state[arm]
        return {'arm': list(arm), 'sampled_value': samples[arm], 'posterior_mean': a / (a + b),
                'reason': 'thompson_sampling_beta_bernoulli'}

    def update(self, arm, success):
        a_b = self.state[tuple(arm)]
        a_b[0 if success else 1] += 1

    def to_json(self):
        return json.dumps({'arms': [list(a) for a in self.arms], 'state': [self.state[a] for a in self.arms]})

    @classmethod
    def from_json(cls, text, seed=0):
        d = json.loads(text)
        obj = cls(d['arms'], [0.5] * len(d['arms']), seed=seed)
        obj.state = {tuple(a): list(s) for a, s in zip(d['arms'], d['state'])}
        return obj


def model_prior_for_arms(model, arms, template, feature_cols=None):
    """Average predicted probability for each arm by substituting the arm into template rows."""
    feature_cols = feature_cols or NUMERIC + CATEGORICAL + [TEXT]
    means = []
    for topic, bucket, hour in arms:
        X = template.copy()
        X['topic'] = topic
        X['duration_bucket'] = bucket
        X['hour_sin'] = np.sin(2 * np.pi * hour / 24)
        X['hour_cos'] = np.cos(2 * np.pi * hour / 24)
        mids = {'0-15': 10, '15-30': 22, '30-45': 38, '45-60': 52, '60+': 90}
        X['duration_seconds'] = mids.get(bucket, 40)
        means.append(float(model.predict_proba(X[feature_cols])[:, 1].mean()))
    return means


def main():
    parser = argparse.ArgumentParser(description='DM karar cekirdegi (Asama 2)')
    sub = parser.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('synthetic-experiment', help='Sentetik veriyle tum hatti calistir (yontem dogrulama)')
    s.add_argument('--n', type=int, default=4000)
    s.add_argument('--seed', type=int, default=7)
    s.add_argument('--signal', type=float, default=1.0)
    p = sub.add_parser('prospective-experiment', help='Onayli prospektif disa aktarimla deney')
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    try:
        if args.cmd == 'synthetic-experiment':
            raw = make_synthetic(args.n, args.seed, args.signal)
            exp_id = f"synthetic_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_s{args.seed}"
        else:
            raw = load_prospective(args.csv, args.manifest)
            exp_id = f"prospective_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_s{args.seed}"
        report, _, _ = run_experiment(raw, seed=args.seed, out_dir=EXPERIMENTS / exp_id)
    except (ComplianceError, LeakageError, ValueError) as exc:
        print('HATA:', exc, file=sys.stderr)
        sys.exit(2)
    print(json.dumps({'experiment': exp_id, 'data_origin': report['data_origin'], 'WARNING': report['WARNING'],
                      'selected_model': report['selected_model'],
                      'test_pr_auc': {m: round(r['test']['pr_auc'], 4) for m, r in report['results'].items()},
                      'prevalence_test': round(report['results']['dummy_prior']['test']['prevalence'], 4)},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
