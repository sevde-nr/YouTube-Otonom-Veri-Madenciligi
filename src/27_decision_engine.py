"""Content decision engine used by `auto_shorts.py prepare` (no LLM, deterministic and audited).

Every decision is labelled with the evidence that produced it, in this priority order:

1. learned_model       : a model promoted by `promote` (prospective, policy-permitted data, pre-declared
                         acceptance test passed, file hash verified) gives Thompson-sampling priors.
2. own_channel_bandit  : Beta-Bernoulli Thompson sampling on our own videos' outcomes, only when that
                         feedback use is enabled in config and enough outcomes exist.
3. heuristic_exploration : no sufficient evidence -> least-tried (topic, duration band) arm, then
                         least-recently used, then a stable hash. Stated as insufficient evidence,
                         never presented as learned.
manual_override        : a person passed --topic; recorded as such.

Synthetic experiments are method checks only and can never drive a decision.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data_sources import DataSourceError, require_derived_allowed  # noqa: E402

CONFIG = ROOT / 'config' / 'decision.json'
OUT = ROOT / 'outputs' / 'decision'
DECISION = OUT / 'decision.json'
STRATEGY_INPUT = OUT / 'strategy_input.json'
LOG = OUT / 'decision_log.jsonl'
APPROVED = OUT / 'approved_model'
OWN_OUTCOMES = ROOT / 'outputs' / 'feedback' / 'own_outcomes.json'
BAND_TO_BUCKET = {'1-15': '0-15', '16-30': '15-30', '31-45': '30-45', '46-60': '45-60'}
BAND_MID_SECONDS = {'1-15': 12, '16-30': 24, '31-45': 38, '46-60': 52}


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'src' / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config(path=CONFIG):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    bad = [b for b in cfg['duration_bands'] if b not in BAND_TO_BUCKET]
    if bad:
        raise ValueError(f'Desteklenmeyen sure bandi: {bad}')
    return cfg


def arms(cfg, topics):
    allowed = [t for t in topics if t in set(cfg.get('topics') or topics)]
    return [(t, b) for t in allowed for b in cfg['duration_bands']]


def read_log(path=LOG):
    if not Path(path).is_file():
        return []
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def stable_hash(*parts) -> int:
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:12], 16)


# ------------------------------------------------------------------ acceptance / promotion
def acceptance(report: dict, min_test_positives: int = 30) -> tuple[bool, list[str]]:
    """Pre-declared test: selected model must beat BOTH baselines beyond its CI and not be worse calibrated."""
    reasons = []
    if report.get('data_origin') != 'prospective':
        reasons.append(f"veri kaynagi {report.get('data_origin')!r}: yalniz prospective veri karar uretebilir")
    res = report.get('results', {})
    best = report.get('selected_model')
    if best not in res:
        return False, reasons + ['secilen model sonuclarda yok']
    test = res[best].get('test', {})
    lo = (test.get('pr_auc_ci95_channel_bootstrap') or [None])[0]
    baselines = {name: res[name]['test']['pr_auc'] for name in ('dummy_prior', 'topic_rate_baseline') if name in res}
    if len(baselines) < 2:
        reasons.append('iki temel model (dummy_prior, topic_rate_baseline) sonucu gerekli')
    elif lo is None or lo <= max(baselines.values()):
        reasons.append(f'PR-AUC %95 GA alt siniri {lo} temel modellerin en iyisini ({max(baselines.values()):.4f}) gecmiyor')
    positives = round(test.get('n', 0) * test.get('prevalence', 0))
    if positives < min_test_positives:
        reasons.append(f'test pozitif sayisi {positives} < {min_test_positives}')
    calibrated = res[best].get('test_calibrated', {})
    if 'dummy_prior' in res and calibrated.get('brier', 1.0) > res['dummy_prior']['test']['brier']:
        reasons.append('kalibre Brier skoru dummy modelden kotu')
    return not reasons, reasons


def promote(report, fitted, calibrator, template, out_dir=APPROVED, registry=None):
    """Save an accepted model with hashes; refuses synthetic data and policy-blocked derived use."""
    ok, reasons = acceptance(report)
    if not ok:
        raise RuntimeError('Model kabul testini gecemedi: ' + '; '.join(reasons))
    require_derived_allowed('Model terfisi', registry)
    import joblib
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / 'model.joblib'
    # Only sklearn objects are stored (the isotonic regressor, not the project wrapper class),
    # so loading never depends on dynamically imported project modules.
    joblib.dump({'model': fitted[report['selected_model']], 'calibrator': calibrator.iso}, model_path)
    template_path = out_dir / 'template.csv'
    template.to_csv(template_path, index=False)
    card = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'data_origin': report['data_origin'],
            'selected_model': report['selected_model'], 'acceptance': 'passed',
            'test': report['results'][report['selected_model']]['test'],
            'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
            'template_sha256': hashlib.sha256(template_path.read_bytes()).hexdigest(),
            'expires_at': report.get('data_expires_at')}
    (out_dir / 'card.json').write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding='utf-8')
    return card


def learned_priors(arm_list, approved_dir=APPROVED, registry=None, now=None):
    """Calibrated success probability per arm from the promoted model, or (None, reason)."""
    card_path = Path(approved_dir) / 'card.json'
    if not card_path.is_file():
        return None, 'kabul edilmis model yok'
    card = json.loads(card_path.read_text(encoding='utf-8'))
    if card.get('acceptance') != 'passed' or card.get('data_origin') != 'prospective':
        return None, 'model karti kabul/veri kaynagi kosulunu saglamiyor'
    if card.get('expires_at'):
        expires = datetime.fromisoformat(card['expires_at'].replace('Z', '+00:00'))
        if (now or datetime.now(timezone.utc)) >= expires:
            return None, 'modelin egitim verisinin saklama suresi dolmus'
    try:
        require_derived_allowed('Ogrenilmis karar', registry)
    except DataSourceError as exc:
        return None, str(exc)
    model_path, template_path = Path(approved_dir) / 'model.joblib', Path(approved_dir) / 'template.csv'
    for path, key in ((model_path, 'model_sha256'), (template_path, 'template_sha256')):
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != card.get(key):
            return None, f'{path.name} hash dogrulamasi basarisiz (yuklenmedi)'
    import joblib
    import pandas as pd
    dm = _load('dm_core', '22_dm_core.py')
    bundle = joblib.load(model_path)  # only after the hash written by promote() matched
    text_cols = dm.CATEGORICAL + [dm.TEXT]
    template = pd.read_csv(template_path, dtype={c: str for c in text_cols}, keep_default_na=False,
                           na_values={c: [''] for c in dm.NUMERIC})  # keep training dtypes (e.g. weekday '3')
    cols = dm.NUMERIC + text_cols
    priors = []
    for topic, band in arm_list:
        X = template.copy()
        X['topic'] = topic
        X['duration_bucket'] = BAND_TO_BUCKET[band]
        X['duration_seconds'] = BAND_MID_SECONDS[band]
        p = bundle['model'].predict_proba(X[cols])[:, 1]
        priors.append(float(np.mean(bundle['calibrator'].predict(p))))
    return priors, None


def own_outcome_counts(arm_list, path=OWN_OUTCOMES):
    counts = {arm: [0, 0] for arm in arm_list}
    if not Path(path).is_file():
        return counts, 0
    rows = json.loads(Path(path).read_text(encoding='utf-8'))
    total = 0
    for row in rows:
        arm = (row.get('topic'), row.get('duration_band'))
        # A PRIVATE video gets no audience: its views are not a content outcome (neither success nor failure).
        if row.get('privacy') == 'private' or row.get('performance_signal') is False:
            continue
        if arm in counts and row.get('success') in (True, False):
            counts[arm][0 if row['success'] else 1] += 1
            total += 1
    return counts, total


# ------------------------------------------------------------------ decision
def _decide(topics, cfg, now=None, log_rows=None, approved_dir=APPROVED, own_path=OWN_OUTCOMES,
           registry=None, manual_topic=None, seed=None, exclude_topics=None):
    now = now or datetime.now(timezone.utc)
    excluded = sorted(set(exclude_topics or []))
    arm_list = [a for a in arms(cfg, topics) if a[0] not in excluded]
    if not arm_list:
        raise ValueError('Karar icin aday kol yok (tum konular dislandi).')
    log_rows = read_log() if log_rows is None else log_rows
    seed = stable_hash(now.date().isoformat(), len(log_rows)) if seed is None else seed
    rng = np.random.default_rng(seed)
    evidence, not_used = {}, []
    tried = {arm: 0 for arm in arm_list}
    last = {arm: '' for arm in arm_list}
    for row in log_rows:
        arm = (row.get('topic'), row.get('duration_band'))
        if arm in tried:
            tried[arm] += 1
            last[arm] = max(last[arm], row.get('created_at_utc', ''))

    if manual_topic:
        if manual_topic not in topics:
            raise ValueError(f'Bilinmeyen konu: {manual_topic}')
        candidates = [a for a in arm_list if a[0] == manual_topic] or [(manual_topic, cfg['duration_bands'][0])]
        arm = min(candidates, key=lambda a: (tried.get(a, 0), last.get(a, ''), stable_hash(seed, *a)))
        return _result('manual_override', arm, now, seed, True, ['Konu kullanici tarafindan secildi.'], {}, not_used)

    priors, reason = learned_priors(arm_list, approved_dir, registry, now)
    counts, n_own = own_outcome_counts(arm_list, own_path)
    if priors is not None:
        strength = float(cfg.get('model_prior_strength', 10))
        samples = {}
        for arm, mean in zip(arm_list, priors):
            m = float(np.clip(mean, 1e-3, 1 - 1e-3))
            a, b = m * strength + counts[arm][0], (1 - m) * strength + counts[arm][1]
            samples[arm] = float(rng.beta(a, b))
        arm = max(samples, key=samples.get)
        evidence = {'model_prior': dict(zip(map('|'.join, arm_list), map(lambda x: round(x, 4), priors))),
                    'own_outcomes_used': n_own}
        return _result('learned_model', arm, now, seed, False,
                       ['Terfi edilmis model onceligi + Thompson ornekleme.'], evidence, not_used)
    not_used.append({'source': 'learned_model', 'reason': reason})

    if cfg.get('own_channel_feedback_allowed') and n_own >= int(cfg.get('min_own_outcomes', 8)):
        samples = {arm: float(rng.beta(1 + s, 1 + f)) for arm, (s, f) in counts.items()}
        arm = max(samples, key=samples.get)
        evidence = {'own_outcomes': n_own, 'counts': {'|'.join(k): v for k, v in counts.items()}}
        return _result('own_channel_bandit', arm, now, seed, n_own < 3 * len(arm_list),
                       ['Kendi kanal sonuclariyla Beta-Bernoulli Thompson ornekleme.'], evidence, not_used)
    not_used.append({'source': 'own_channel_bandit',
                     'reason': 'config ile kapali' if not cfg.get('own_channel_feedback_allowed')
                     else f'yetersiz kendi sonuc ({n_own} < {cfg.get("min_own_outcomes", 8)})'})

    arm = min(arm_list, key=lambda a: (tried[a], last[a], stable_hash(seed, *a)))
    return _result('heuristic_exploration', arm, now, seed, True,
                   ['Yeterli kanit yok: en az denenmis (konu, sure) kolu secildi; tekrar onlenir.',
                    'Bu bir ogrenilmis model karari DEGILDIR.'],
                   {'times_tried': tried[arm], 'arms_total': len(arm_list)}, not_used)


def decide(topics, cfg, now=None, log_rows=None, approved_dir=APPROVED, own_path=OWN_OUTCOMES,
           registry=None, manual_topic=None, seed=None, exclude_topics=None):
    """exclude_topics: topics already on the channel / produced; they are removed before ANY decision rule."""
    result = _decide(topics, cfg, now, log_rows, approved_dir, own_path, registry, manual_topic, seed, exclude_topics)
    result['excluded_topics'] = sorted(set(exclude_topics or []))
    return result


def _result(kind, arm, now, seed, insufficient, reasons, evidence, not_used):
    return {'schema_version': 1, 'created_at_utc': now.isoformat(), 'decision_type': kind,
            'learned': kind == 'learned_model', 'insufficient_evidence': insufficient,
            'topic': arm[0], 'duration_band': arm[1], 'seed': seed, 'reasons': reasons,
            'evidence': evidence, 'sources_not_used': not_used,
            'llm_used': False}


def write_outputs(decision, out_dir=OUT):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'decision.json').write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding='utf-8')
    strategy = {'topic': decision['topic'], 'duration_band_seconds': decision['duration_band'],
                'weekday_utc': None, 'hour_utc': None, 'decision_type': decision['decision_type'],
                'method': 'decision_engine_v1 (27_decision_engine.py)'}
    for key in ('planned_duration_seconds', 'expected_publish_hour_tsi', 'experimental', 'model_reliable'):
        if key in decision:
            strategy[key] = decision[key]
    (out_dir / 'strategy_input.json').write_text(json.dumps(strategy, indent=2, ensure_ascii=False), encoding='utf-8')
    with (out_dir / 'decision_log.jsonl').open('a', encoding='utf-8') as stream:
        row = {k: decision[k] for k in ('created_at_utc', 'decision_type', 'topic', 'duration_band', 'insufficient_evidence')}
        row.update({k: decision[k] for k in ('experimental', 'model_reliable', 'planned_duration_seconds',
                                              'expected_publish_hour_tsi', 'learned_fallback') if k in decision})
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    return out_dir / 'strategy_input.json'


def main():
    parser = argparse.ArgumentParser(description='Icerik karar motoru (ogrenilmis / kendi kanal / sezgisel)')
    sub = parser.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('decide')
    d.add_argument('--topic', default=None, help='Elle konu (manual_override olarak kaydedilir)')
    p = sub.add_parser('promote', help='Onayli prospektif disa aktarimla egit, kabul testini gecerse terfi et')
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    try:
        if args.cmd == 'decide':
            topics = list(_load('script_gen', '10_script_generation.py').BRIEFS)
            decision = decide(topics, load_config(), manual_topic=args.topic)
            path = write_outputs(decision)
            print(json.dumps({k: decision[k] for k in ('decision_type', 'learned', 'insufficient_evidence',
                                                       'topic', 'duration_band', 'reasons')}, ensure_ascii=False, indent=2))
            print('Strateji girdisi:', path)
        else:
            dm = _load('dm_core', '22_dm_core.py')
            raw = dm.load_prospective(args.csv, args.manifest)
            report, fitted, calibrator = dm.run_experiment(raw, seed=args.seed)
            report['data_expires_at'] = raw.attrs.get('expires_at')
            template = dm.build_features(raw).sample(min(500, len(raw)), random_state=args.seed)
            print(json.dumps(promote(report, fitted, calibrator, template), indent=2, ensure_ascii=False))
    except (RuntimeError, ValueError, DataSourceError) as exc:
        print('HATA:', exc, file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
