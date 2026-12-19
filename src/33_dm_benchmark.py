"""Data-mining benchmark: cleaning + EDA + leakage-safe multi-algorithm comparison (classification AND regression).

Problem (pre-publication prediction): from features known BEFORE upload (topic, planned duration, title
structure, publish hour/weekday, channel size at discovery) predict the video's performance at a FIXED horizon
after publication. Post-publication counts (views/likes/comments, growth) are never inputs.
  * classification: 'high performer' = top 20 % of log(views at horizon) within channel-size strata,
    thresholds fitted on the training part only (22_dm_core.fit_label_thresholds);
  * regression: log1p(views at horizon).
Default horizon h24: the collector can measure h168 for NO video before collection ends (18 Dec 23:59 TSI) and
h72 only for part of them (see outputs/dm_report/inventory.md) - a horizon that cannot be measured is no target.

Scientific guards: one row per video (snapshot rows never cross parts), chronological train/val/test with an
embargo of the label horizon, preprocessing inside sklearn Pipelines (fit on train only), hyper-parameters and
decision threshold chosen on validation only, test evaluated once per model after selection, channel-bootstrap
CI, separate metrics for channels never seen in training, fixed seeds, data hash + code version recorded.

Data: 'synthetic' (method development ONLY, never presented as real performance) or 'prospective' collector
exports when YouTube derived-metrics use is permitted (22_dm_core.load_prospective enforces it).

  python src/33_dm_benchmark.py --source synthetic [--horizon h24] [--n 4000] [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, matthews_corrcoef, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
EXPERIMENTS = ROOT / 'outputs' / 'experiments'
N_JOBS = int(os.environ.get('YTO_DM_N_JOBS', '2'))  # bounded CPU use (laptop shares it with production)
MAX_SHORTS_SECONDS = 180
HORIZON_HOURS = {'h24': 24, 'h48': 48, 'h72': 72, 'h168': 168}


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'src' / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dm = _load('dm_core_bench', '22_dm_core.py')


# --------------------------------------------------------------------------- data
def make_synthetic_dirty(n=4000, seed=0, signal=1.0, dirt=True):
    """22_dm_core synthetic data + realistic defects (duplicate snapshot rows, missing values, impossible values)
    so that the cleaning step is exercised. Clearly labelled synthetic."""
    df = dm.make_synthetic(n=n, seed=seed, signal=signal)
    rng = np.random.default_rng(seed + 1000)
    df['h48_views'] = (df['h24_views'] + df['h72_views']) // 2
    df['default_language'] = rng.choice(['en', 'en', 'en', 'en-US', 'es', 'hi', ''], len(df))
    if dirt:
        dup = df.sample(frac=0.02, random_state=seed)            # re-collected snapshot of the same video
        df = pd.concat([df, dup], ignore_index=True)
        idx = rng.choice(len(df), size=max(1, len(df) // 100), replace=False)
        df.loc[idx, 'duration_seconds'] = np.nan
        bad = rng.choice(len(df), size=max(1, len(df) // 200), replace=False)
        df.loc[bad, 'duration_seconds'] = 3600                    # not a short
        neg = rng.choice(len(df), size=max(1, len(df) // 400), replace=False)
        df.loc[neg, 'h24_views'] = -1                             # impossible counter value
    df.attrs['data_origin'] = 'synthetic'
    return df


def clean(df, horizon):
    """Returns (clean_df, log). Never imputes the target; every removal is counted."""
    origin = df.attrs.get('data_origin')
    log = [{'step': 'baslangic', 'rows': int(len(df))}]

    def step(name, frame):
        log.append({'step': name, 'rows': int(len(frame)), 'removed': int(log[-1]['rows'] - len(frame))})
        return frame
    out = df.copy()
    out['published_at'] = pd.to_datetime(out['published_at'], utc=True, errors='coerce')
    out = step('gecersiz yayin zamani', out[out['published_at'].notna()])
    out = out.sort_values('published_at')
    out = step('tekrarlanan video_id (ilk kayit tutulur)', out.drop_duplicates('video_id', keep='first'))
    out['duration_seconds'] = pd.to_numeric(out['duration_seconds'], errors='coerce')
    out = step('eksik sure', out[out['duration_seconds'].notna()])
    out = step(f'sure 1..{MAX_SHORTS_SECONDS} sn disi', out[out['duration_seconds'].between(1, MAX_SHORTS_SECONDS)])
    target = f'{horizon}_views'
    out[target] = pd.to_numeric(out[target], errors='coerce')
    out = step(f'{target} eksik veya negatif (hedef doldurulmaz)', out[out[target].notna() & (out[target] >= 0)])
    out['title'] = out['title'].fillna('').astype(str).str.strip()
    out['topic'] = out['topic'].fillna('unknown').astype(str)
    out = out.reset_index(drop=True)
    out.attrs['data_origin'] = origin
    return out, log


# --------------------------------------------------------------------------- EDA
def _plt():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def eda(raw, cleaned, clean_log, horizon, out_dir):
    """Tables (csv/json) + figures (png, if matplotlib exists). Only on permitted data (synthetic or derived-allowed)."""
    plt = _plt()
    out_dir = Path(out_dir)
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    target = f'{horizon}_views'
    feats = dm.build_features(cleaned)
    y_log = np.log1p(cleaned[target].astype(float))
    res = {'rows_before': int(len(raw)), 'rows_after': int(len(cleaned)), 'cleaning_log': clean_log}
    res['missing_before'] = {c: int(v) for c, v in raw.isna().sum().items() if v}
    res['duplicates_before'] = int(raw['video_id'].duplicated().sum())
    res['dtypes_after'] = {c: str(t) for c, t in cleaned.dtypes.items()}
    q1, q3 = np.percentile(y_log, [25, 75])
    res['outliers_iqr_log_target'] = int(((y_log < q1 - 1.5 * (q3 - q1)) | (y_log > q3 + 1.5 * (q3 - q1))).sum())
    d = cleaned['duration_seconds']
    dq1, dq3 = np.percentile(d, [25, 75])
    res['outliers_iqr_duration'] = int(((d < dq1 - 1.5 * (dq3 - dq1)) | (d > dq3 + 1.5 * (dq3 - dq1))).sum())
    res['topic_counts'] = cleaned['topic'].value_counts().to_dict()
    res['duration_bucket_counts'] = feats['duration_bucket'].value_counts().sort_index().to_dict()
    per_channel = cleaned.groupby('channel_id').size()
    res['videos_per_channel'] = {'channels': int(per_channel.size), 'median': float(per_channel.median()),
                                 'max': int(per_channel.max()), 'share_top10_channels': float(per_channel.nlargest(10).sum() / len(cleaned))}
    if 'default_language' in cleaned:
        res['language_counts'] = cleaned['default_language'].replace('', 'bilinmiyor').value_counts().to_dict()
    pub = cleaned['published_at']
    res['publish_hour_counts_utc'] = pub.dt.hour.value_counts().sort_index().to_dict()
    res['publish_weekday_counts'] = pub.dt.weekday.value_counts().sort_index().to_dict()
    res['target_log_summary'] = {k: float(v) for k, v in y_log.describe().items()}
    num = feats[dm.NUMERIC].assign(log_target=y_log.values)
    corr = num.corr(method='spearman')['log_target'].drop('log_target').sort_values()
    res['spearman_with_log_target'] = {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in corr.items()}
    corr.to_csv(out_dir / 'spearman_with_target.csv', header=['spearman'])
    # class balance of the classification label (thresholds fitted on the train part, as in training)
    parts = dm.temporal_split(cleaned, embargo_hours=HORIZON_HOURS[horizon])
    spec = dm.fit_label_thresholds(parts['train'], horizon=target)
    res['class_balance'] = {k: {'n': int(len(p)), 'positive_rate': float((dm.apply_labels(p, spec) == 1).mean())}
                            for k, p in parts.items()}
    with open(out_dir / 'eda.json', 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=str)
    pd.DataFrame(clean_log).to_csv(out_dir / 'cleaning_log.csv', index=False)
    if plt is None:
        res['figures'] = 'matplotlib yok: grafik uretilmedi'
        return res

    def bar(series, title, name, xlabel=''):
        fig, ax = plt.subplots(figsize=(7, 3.6))
        series.plot.bar(ax=ax, color='#4C72B0')
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('video')
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=120)
        plt.close(fig)
    bar(cleaned['topic'].value_counts(), 'Konu dagilimi', 'topic_counts.png')
    bar(feats['duration_bucket'].value_counts().sort_index(), 'Sure bandi dagilimi (sn)', 'duration_buckets.png')
    bar(pub.dt.hour.value_counts().sort_index(), 'Yayin saati (UTC)', 'publish_hour.png', 'saat')
    bar(pd.Series({k: v['positive_rate'] for k, v in res['class_balance'].items()}), 'Pozitif sinif orani', 'class_balance.png')
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(y_log, bins=40, color='#55A868')
    ax.set_title(f'log1p({target}) dagilimi')
    fig.tight_layout()
    fig.savefig(fig_dir / 'target_hist.png', dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(cleaned['duration_seconds'], bins=40, color='#8172B2')
    ax.set_title('Video suresi (sn)')
    fig.tight_layout()
    fig.savefig(fig_dir / 'duration_hist.png', dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    corr.plot.barh(ax=ax, color=['#C44E52' if v < 0 else '#4C72B0' for v in corr])
    ax.set_title('Spearman: ozellik ~ log hedef')
    fig.tight_layout()
    fig.savefig(fig_dir / 'spearman.png', dpi=120)
    plt.close(fig)
    return res


# --------------------------------------------------------------------------- models
def _xgb():
    try:
        import xgboost  # noqa: F401
        return xgboost
    except ImportError:
        return None


def classifier_grid(seed):
    """name -> list of (params label, unfitted pipeline). Small grids: selection on validation only."""
    pre, pre_nt = dm.preprocessor, lambda: dm.preprocessor(False)
    g = {
        'dummy_prior': [('prior', Pipeline([('pre', pre_nt()), ('m', DummyClassifier(strategy='prior'))]))],
        'logreg': [(f'C={c}', Pipeline([('pre', pre()), ('m', LogisticRegression(max_iter=3000, C=c, class_weight='balanced'))]))
                   for c in (0.1, 1.0)],
        'decision_tree': [(f'depth={d}', Pipeline([('pre', pre_nt()), ('m', DecisionTreeClassifier(
            max_depth=d, min_samples_leaf=20, class_weight='balanced', random_state=seed))])) for d in (4, 8)],
        'random_forest': [(f'leaf={l}', Pipeline([('pre', pre()), ('m', RandomForestClassifier(
            n_estimators=200, min_samples_leaf=l, class_weight='balanced_subsample', n_jobs=N_JOBS, random_state=seed))]))
            for l in (5, 20)],
        'extra_trees': [(f'leaf={l}', Pipeline([('pre', pre()), ('m', ExtraTreesClassifier(
            n_estimators=200, min_samples_leaf=l, class_weight='balanced_subsample', n_jobs=N_JOBS, random_state=seed))]))
            for l in (5, 20)],
        'hist_gb': [(f'lr={lr}', Pipeline([('pre', pre_nt()), ('m', HistGradientBoostingClassifier(
            max_iter=200, learning_rate=lr, early_stopping=False, class_weight='balanced', random_state=seed))]))
            for lr in (0.03, 0.1)],
    }
    xgb = _xgb()
    if xgb is not None:
        g['xgboost'] = [(f'depth={d}', Pipeline([('pre', pre_nt()), ('m', xgb.XGBClassifier(
            n_estimators=300, max_depth=d, learning_rate=0.05, subsample=0.8, n_jobs=N_JOBS, random_state=seed,
            eval_metric='logloss'))])) for d in (3, 6)]
    return g


def regressor_grid(seed):
    pre, pre_nt = dm.preprocessor, lambda: dm.preprocessor(False)
    return {
        'dummy_mean': [('mean', Pipeline([('pre', pre_nt()), ('m', DummyRegressor())]))],
        'ridge': [(f'alpha={a}', Pipeline([('pre', pre()), ('m', Ridge(alpha=a))])) for a in (1.0, 10.0)],
        'decision_tree': [(f'depth={d}', Pipeline([('pre', pre_nt()), ('m', DecisionTreeRegressor(
            max_depth=d, min_samples_leaf=20, random_state=seed))])) for d in (4, 8)],
        'random_forest': [(f'leaf={l}', Pipeline([('pre', pre()), ('m', RandomForestRegressor(
            n_estimators=200, min_samples_leaf=l, n_jobs=N_JOBS, random_state=seed))])) for l in (5, 20)],
        'extra_trees': [(f'leaf={l}', Pipeline([('pre', pre()), ('m', ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=l, n_jobs=N_JOBS, random_state=seed))])) for l in (5, 20)],
        'hist_gb': [(f'lr={lr}', Pipeline([('pre', pre_nt()), ('m', HistGradientBoostingRegressor(
            max_iter=200, learning_rate=lr, early_stopping=False, random_state=seed))])) for lr in (0.03, 0.1)],
    }


def class_metrics(y, p, thr):
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    pred = (p >= thr).astype(int)
    two = len(set(y)) > 1
    return {'n': int(len(y)), 'prevalence': float(y.mean()), 'threshold': float(thr),
            'accuracy': float(accuracy_score(y, pred)), 'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'precision': float(precision_score(y, pred, zero_division=0)), 'recall': float(recall_score(y, pred, zero_division=0)),
            'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
            'roc_auc': float(roc_auc_score(y, p)) if two else None,
            'pr_auc': float(average_precision_score(y, p)) if two else None,
            'mcc': float(matthews_corrcoef(y, pred)), 'brier': float(brier_score_loss(y, p)),
            'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def reg_metrics(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return {'n': int(len(y)), 'mae': float(mean_absolute_error(y, p)), 'rmse': float(math.sqrt(mean_squared_error(y, p))),
            'r2': float(r2_score(y, p))}


def best_threshold(y, p):
    """Decision threshold maximising macro F1 on VALIDATION (never on test)."""
    cands = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 49)))
    scores = [f1_score(y, (p >= t).astype(int), average='macro', zero_division=0) for t in cands]
    return float(cands[int(np.argmax(scores))]) if len(cands) else 0.5


def prepare_parts(cleaned, horizon):
    target = f'{horizon}_views'
    parts = dm.temporal_split(cleaned, embargo_hours=HORIZON_HOURS[horizon])
    ids = {k: set(v['video_id']) for k, v in parts.items()}
    if ids['train'] & ids['val'] or ids['train'] & ids['test'] or ids['val'] & ids['test']:
        raise dm.LeakageError('Ayni video birden fazla bolumde (snapshot sizintisi).')
    spec = dm.fit_label_thresholds(parts['train'], horizon=target)
    data = {}
    for name, part in parts.items():
        X = dm.build_features(part)
        y_cls = dm.apply_labels(part, spec)
        y_reg = np.log1p(part[target].astype(float))
        mask = (y_cls >= 0).values
        data[name] = (X[mask], y_cls[mask].astype(int), y_reg[mask])
    return data, spec


def run_benchmark(cleaned, horizon='h24', seeds=(0, 1, 2), out_dir=None, log=print):
    origin = cleaned.attrs.get('data_origin')
    if origin not in ('synthetic', 'prospective'):
        raise dm.ComplianceError('Veri kaynagi bilinmiyor; yalniz synthetic veya izinli prospective veri.')
    data, spec = prepare_parts(cleaned, horizon)
    cols = dm.NUMERIC + dm.CATEGORICAL + [dm.TEXT]
    dm.leakage_check(cols)
    Xtr, ytr, rtr = data['train']
    Xv, yv, rv = data['val']
    Xt, yt, rt = data['test']
    unseen = ~Xt['channel_id'].isin(set(Xtr['channel_id'])).values
    cls_runs, reg_runs, fitted_first = {}, {}, {}
    for seed in seeds:
        # ---- classification
        for name, cands in classifier_grid(seed).items():
            t0 = time.time()
            scored = []
            for label, model in cands:
                model.fit(Xtr[cols], ytr)
                pv = model.predict_proba(Xv[cols])[:, 1]
                scored.append((average_precision_score(yv, pv) if len(set(yv)) > 1 else 0.0, label, model, pv))
            score, label, model, pv = max(scored, key=lambda s: s[0])   # validation only
            thr = best_threshold(yv, pv) if name != 'dummy_prior' else 0.5
            pt = model.predict_proba(Xt[cols])[:, 1]
            r = {'params': label, 'val_pr_auc': float(score), 'val': class_metrics(yv, pv, thr), 'test': class_metrics(yt, pt, thr),
                 'fit_seconds': round(time.time() - t0, 2)}
            if unseen.sum() >= 30 and len(set(yt[unseen])) > 1:
                r['test_unseen_channels'] = class_metrics(yt[unseen], pt[unseen], thr)
            if seed == seeds[0]:
                r['test']['pr_auc_ci95_channel_bootstrap'] = dm.channel_bootstrap_ci(yt, pt, Xt['channel_id'], seed=seed)
                fitted_first[name] = model
            cls_runs.setdefault(name, []).append(r)
        base = dm.TopicSizeRateBaseline().fit(Xtr, ytr)               # heuristic (non-ML) baseline
        pv, pt = base.predict_proba(Xv)[:, 1], base.predict_proba(Xt)[:, 1]
        thr = best_threshold(yv, pv)
        r = {'params': 'topic x duration rate, shrinkage 20', 'val': class_metrics(yv, pv, thr), 'test': class_metrics(yt, pt, thr)}
        if seed == seeds[0]:
            r['test']['pr_auc_ci95_channel_bootstrap'] = dm.channel_bootstrap_ci(yt, pt, Xt['channel_id'], seed=seed)
            fitted_first['topic_rate_baseline'] = base
        cls_runs.setdefault('topic_rate_baseline', []).append(r)
        # ---- regression
        for name, cands in regressor_grid(seed).items():
            scored = []
            for label, model in cands:
                model.fit(Xtr[cols], rtr)
                pv = model.predict(Xv[cols])
                scored.append((mean_absolute_error(rv, pv), label, model))
            mae, label, model = min(scored, key=lambda s: s[0])
            r = {'params': label, 'val': reg_metrics(rv, model.predict(Xv[cols])), 'test': reg_metrics(rt, model.predict(Xt[cols]))}
            reg_runs.setdefault(name, []).append(r)
        log(f'seed {seed} tamam')
    learned = [m for m in cls_runs if m not in ('dummy_prior', 'topic_rate_baseline')]
    selected = max(learned, key=lambda m: np.mean([r['val_pr_auc'] for r in cls_runs[m]]))   # validation only
    reg_learned = [m for m in reg_runs if m != 'dummy_mean']
    reg_selected = min(reg_learned, key=lambda m: np.mean([r['val']['mae'] for r in reg_runs[m]]))
    calibrator = dm.IsotonicCalibrator().fit(fitted_first[selected].predict_proba(Xv[cols])[:, 1], yv)
    p_cal = calibrator.transform(fitted_first[selected].predict_proba(Xt[cols])[:, 1])
    # 27_decision_engine.acceptance-compatible block (first seed, single fitted model per name)
    results = {name: {'test': runs[0]['test']} for name, runs in cls_runs.items()}
    results[selected]['test_calibrated'] = {'brier': float(brier_score_loss(yt, p_cal))}
    summary_cls = summarise(cls_runs)
    summary_reg = summarise(reg_runs)
    verdict = compare_to_baselines(summary_cls, selected, summary_reg, reg_selected, results)
    report = {
        'data_origin': origin,
        'WARNING': 'SENTETIK VERI: yontem dogrulamasidir, gercek performans DEGILDIR.' if origin == 'synthetic' else None,
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'seeds': list(seeds),
        'code_version': dm._code_version(),
        'data_sha256': hashlib.sha256(pd.util.hash_pandas_object(cleaned, index=False).values.tobytes()).hexdigest(),
        'problem': {'type': 'yayin oncesi tahmin', 'horizon': horizon, 'features': cols,
                    'classification_label': f'egitim bolumunde kanal-buyuklugu katmanlarinda log({horizon}_views) ust %20',
                    'regression_target': f'log1p({horizon}_views)'},
        'split': {k: int(len(v[1])) for k, v in data.items()}, 'embargo_hours': HORIZON_HOURS[horizon],
        'test_unseen_channel_rows': int(unseen.sum()), 'channels_shared_train_test': int((~unseen).sum()),
        'xgboost': 'kurulu' if _xgb() else 'KURULU DEGIL (kurulum onay ister; karsilastirmaya alinmadi)',
        'selected_model': selected, 'selection_metric': 'ortalama validation PR-AUC',
        'regression_selected_model': reg_selected, 'regression_selection_metric': 'ortalama validation MAE',
        'classification': cls_runs, 'regression': reg_runs, 'summary_classification': summary_cls,
        'summary_regression': summary_reg, 'results': results, 'verdict': verdict,
        'label_spec': {'edges': spec['edges'], 'quantile': spec['quantile'], 'horizon': spec['horizon'],
                       'thresholds': {str(k): v for k, v in spec['thresholds'].items()}},
    }
    if out_dir is not None:
        write_outputs(report, out_dir)
    return report, fitted_first, calibrator


def summarise(runs):
    """mean and sd over seeds of every scalar test metric."""
    out = {}
    for name, rs in runs.items():
        keys = [k for k, v in rs[0]['test'].items() if isinstance(v, (int, float)) and k != 'n']
        out[name] = {}
        for k in keys:
            vals = [r['test'][k] for r in rs if isinstance(r['test'].get(k), (int, float))]
            out[name][k] = {'mean': float(np.mean(vals)), 'sd': float(np.std(vals))} if vals else None
    return out


def compare_to_baselines(s_cls, selected, s_reg, reg_selected, results):
    def m(s, name, k):
        v = s.get(name, {}).get(k)
        return v['mean'] if v else None
    best_base = max(m(s_cls, b, 'pr_auc') or 0 for b in ('dummy_prior', 'topic_rate_baseline'))
    lo = (results[selected]['test'].get('pr_auc_ci95_channel_bootstrap') or [None])[0]
    beats_cls = lo is not None and lo > best_base
    beats_reg = (m(s_reg, reg_selected, 'mae') or 1e9) < (m(s_reg, 'dummy_mean', 'mae') or 0)
    return {'classification': (f"{selected}: test PR-AUC {m(s_cls, selected, 'pr_auc'):.4f}, CI alt siniri {lo} "
                               f"{'>' if beats_cls else '<='} en iyi temel model {best_base:.4f} -> "
                               + ('temel modeli GECIYOR' if beats_cls else 'temel modeli GECEMIYOR')),
            'regression': (f"{reg_selected}: test MAE {m(s_reg, reg_selected, 'mae'):.4f} vs dummy_mean "
                           f"{m(s_reg, 'dummy_mean', 'mae'):.4f} -> " + ('daha iyi' if beats_reg else 'daha iyi DEGIL')),
            'beats_baselines_classification': bool(beats_cls), 'beats_baseline_regression': bool(beats_reg)}


# --------------------------------------------------------------------------- outputs
CLS_COLS = ['accuracy', 'balanced_accuracy', 'precision', 'recall', 'macro_f1', 'roc_auc', 'pr_auc', 'mcc', 'brier']
REG_COLS = ['mae', 'rmse', 'r2']
LOWER_BETTER = {'brier', 'mae', 'rmse'}


def table(summary, cols):
    rows = []
    for name, s in summary.items():
        row = {'model': name}
        for c in cols:
            v = s.get(c)
            row[c] = f"{v['mean']:.4f} ± {v['sd']:.4f}" if v else 'n/a'
        rows.append(row)
    return pd.DataFrame(rows)


def md_table(df):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    lines += ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in df.itertuples(index=False)]
    return '\n'.join(lines)


def winners(summary, cols):
    out = {}
    for c in cols:
        vals = {n: s[c]['mean'] for n, s in summary.items() if s.get(c)}
        if vals:
            out[c] = (min if c in LOWER_BETTER else max)(vals, key=vals.get)
    return out


def write_outputs(report, out_dir):
    plt = _plt()
    out_dir = Path(out_dir)
    (out_dir / 'figures').mkdir(parents=True, exist_ok=True)
    (out_dir / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    tc = table(report['summary_classification'], CLS_COLS)
    tr = table(report['summary_regression'], REG_COLS)
    tc.to_csv(out_dir / 'classification_table.csv', index=False)
    tr.to_csv(out_dir / 'regression_table.csv', index=False)
    wc, wr = winners(report['summary_classification'], CLS_COLS), winners(report['summary_regression'], REG_COLS)
    md = [f"# DM karsilastirmasi ({report['data_origin']}, ufuk {report['problem']['horizon']})", '']
    if report['WARNING']:
        md += [f"**{report['WARNING']}**", '']
    md += [f"Bolunme: {report['split']} (embargo {report['embargo_hours']} sa), test icinde egitimde gorulmemis kanal satiri: "
           f"{report['test_unseen_channel_rows']}. Tohumlar: {report['seeds']}. XGBoost: {report['xgboost']}.", '',
           '## Siniflandirma (test, ortalama ± sd)', '', md_table(tc), '',
           'Metrige gore en iyi: ' + ', '.join(f'{k}: {v}' for k, v in wc.items()), '',
           '## Regresyon (test, log1p goruntulenme)', '', md_table(tr), '',
           'Metrige gore en iyi: ' + ', '.join(f'{k}: {v}' for k, v in wr.items()), '',
           '## Karar', '', f"- {report['verdict']['classification']}", f"- {report['verdict']['regression']}",
           f"- Secim: {report['selected_model']} ({report['selection_metric']}); regresyon {report['regression_selected_model']}.", '']
    (out_dir / 'README.md').write_text('\n'.join(md), encoding='utf-8')
    if plt is None:
        return
    for summary, cols, name in ((report['summary_classification'], ['pr_auc', 'roc_auc', 'macro_f1', 'balanced_accuracy', 'mcc'], 'classification_metrics.png'),
                                (report['summary_regression'], REG_COLS, 'regression_metrics.png')):
        models = list(summary)
        fig, ax = plt.subplots(figsize=(10, 4.2))
        w = 0.8 / len(cols)
        for i, c in enumerate(cols):
            vals = [summary[m][c]['mean'] if summary[m].get(c) else 0 for m in models]
            errs = [summary[m][c]['sd'] if summary[m].get(c) else 0 for m in models]
            ax.bar(np.arange(len(models)) + i * w, vals, w, yerr=errs, label=c)
        ax.set_xticks(np.arange(len(models)) + 0.4 - w / 2)
        ax.set_xticklabels(models, rotation=30, ha='right')
        ax.legend(fontsize=8)
        ax.set_title(name.replace('_', ' ').replace('.png', '') + f" ({report['data_origin']})")
        fig.tight_layout()
        fig.savefig(out_dir / 'figures' / name, dpi=120)
        plt.close(fig)
    cm = report['classification'][report['selected_model']][0]['test']['confusion_matrix']
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha='center', va='center')
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xlabel('tahmin')
    ax.set_ylabel('gercek')
    ax.set_title(f"Karisiklik: {report['selected_model']}")
    fig.tight_layout()
    fig.savefig(out_dir / 'figures' / 'confusion_matrix.png', dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- heavy-work lock
class HeavyWork:
    """Shared lock for CPU/GPU-heavy offline work (training, quality experiments). The autopilot does not start
    production while it is held, and heavy work does not start while production holds the autopilot lock."""

    def __init__(self, path=None, what='dm_benchmark'):
        import autopilot as ap
        self.ap, self.path, self.what = ap, Path(path) if path else ap.LOCK.with_name('heavy_work.lock'), what
        self.lock = ap.RunLock(self.path)

    def __enter__(self):
        if self.ap.LOCK.exists():
            try:
                old = json.loads(self.ap.LOCK.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                old = {}
            if old.get('pid') and self.ap.pid_alive(old['pid']):
                raise self.ap.AutopilotStop('Uretim calisiyor; agir is (egitim/deney) sonra calistirilmali.', 'production_running')
        self.lock.acquire({'heavy_work': self.what})
        return self

    def __exit__(self, *exc):
        self.lock.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', choices=('synthetic', 'prospective'), default='synthetic')
    p.add_argument('--export', type=Path, help='prospective disa aktarim CSV (manifest yaninda .manifest.json)')
    p.add_argument('--horizon', choices=sorted(HORIZON_HOURS), default='h24')
    p.add_argument('--n', type=int, default=4000)
    p.add_argument('--signal', type=float, default=1.0, help='sentetik: 0 = hedef ozelliklerden bagimsiz (negatif kontrol)')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--no-eda', action='store_true')
    a = p.parse_args()
    if a.source == 'synthetic':
        raw = make_synthetic_dirty(a.n, seed=a.seeds[0], signal=a.signal)
    else:
        if not a.export:
            raise SystemExit('--export gerekli')
        raw = dm.load_prospective(a.export, a.export.with_suffix('.manifest.json'))   # refuses if not permitted
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = EXPERIMENTS / (f"dm_benchmark_{stamp}_{a.source}_{a.horizon}" + ('' if a.signal == 1.0 else f'_signal{a.signal}'))
    with HeavyWork():
        cleaned, clog = clean(raw, a.horizon)
        if not a.no_eda:
            eda(raw, cleaned, clog, a.horizon, out / 'eda')
        report, _, _ = run_benchmark(cleaned, a.horizon, tuple(a.seeds), out)
    print((out / 'README.md').read_text(encoding='utf-8'))
    print('Cikti:', out)


if __name__ == '__main__':
    main()
