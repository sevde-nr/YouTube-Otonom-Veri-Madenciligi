"""Learned content decision (shadow mode) + one-command decision simulation for the course demo.

    python src/38_learned_decision.py simulate                 # newest REAL academic model (shadow, no production change)
    python src/38_learned_decision.py simulate --source synthetic   # method demo; labelled SENTETIK

What it does:
  1. builds content candidates = producible scripts (10_script_generation.BRIEFS, curated library) x planned
     durations (production profile target_seconds) x publish slots (upload_policy schedule.hours_tsi);
  2. checks, per candidate and feature, whether the value is represented in the model's training data
     (support); a candidate with an unrepresented decision feature gets NO learned score;
  3. predicts P(h24 >= threshold) and expected h24 views with a bootstrap ensemble (mean, sd, p10-p90);
  4. picks the best supported candidate, reports margin vs. uncertainty, and compares with the current
     heuristic engine (27_decision_engine) on the same topics;
  5. writes decision_report.{json,md}, candidates.csv and a handoff strategy file in an isolated folder,
     and prints the production command. It never writes live production files.

Shadow hook: auto_shorts.prepare calls shadow(decision) after the heuristic decision; the learned choice is
only logged (outputs/decision/shadow/). config/decision.json learned_mode: off | shadow (default). There is
no active mode in this version: activation needs the pre-declared acceptance result AND a separate user
approval, and is then a code change reviewed with the user.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data_sources import DataSourceError, academic_allowed  # noqa: E402

EXPERIMENTS = ROOT / 'outputs' / 'experiments'
SIM_OUT = ROOT / 'outputs' / 'decision_sim'
SHADOW_OUT = ROOT / 'outputs' / 'decision' / 'shadow'
DECISION_CFG = ROOT / 'config' / 'decision.json'
PROFILES = ROOT / 'config' / 'production_profiles.json'
UPLOAD_POLICY = ROOT / 'config' / 'upload_policy.json'
HISTORY = ROOT / 'outputs' / 'automation' / 'production_history.jsonl'
TSI = timezone(timedelta(hours=3))
MIN_SUPPORT = 30          # training rows needed for a categorical value / neighbourhood
DURATION_WINDOW = 5.0     # seconds, neighbourhood for duration support
HOUR_WINDOW = 1           # hours (circular) for publish-hour support
UMBRELLA = ('Artificial Intelligence', 'General Knowledge', 'Geography', 'Science', 'Space', 'Technology')
HASHTAG_UMBRELLA = {'#astronomy': 'Space', '#space': 'Space', '#technology': 'Technology', '#ai': 'Artificial Intelligence',
                    '#geography': 'Geography', '#earth': 'Geography', '#geology': 'Geography'}


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'src' / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


# --------------------------------------------------------------------------- model bundle
class BundleError(RuntimeError):
    pass


TIME_COLS = {'hour_sin', 'hour_cos', 'weekday'}


def uses_time(feature_cols):
    return bool(set(feature_cols or ()) & TIME_COLS)


def find_bundle(source='real', root=EXPERIMENTS, time_free=True):
    """Newest decision_model/ whose card matches the requested origin (real = prospective_academic).
    time_free=True (default): only models WITHOUT publish hour/day inputs; an hour-based model is never fed a
    substitute hour."""
    want = 'synthetic' if source == 'synthetic' else 'prospective_academic'
    cands = []
    for card in Path(root).glob('real_dm_*/decision_model/model_card.json'):
        c = _json(card, {})
        if c.get('data_origin') == want and not (time_free and uses_time(c.get('feature_cols'))):
            cands.append((c.get('created_at', ''), card.parent))
    if not cands:
        raise BundleError(f'{want} {"saatten bagimsiz " if time_free else ""}karar modeli bulunamadi (once: python src/37_real_dm.py --source '
                          f'{"synthetic" if want == "synthetic" else "real"}).')
    return max(cands)[1]


def load_bundle(model_dir, now=None, registry=None):
    """Verifies card, sha256, expiry and (for real data) the academic permission BEFORE unpickling."""
    model_dir = Path(model_dir)
    card = _json(model_dir / 'model_card.json')
    if not card:
        raise BundleError(f'model_card.json yok/okunamadi: {model_dir}')
    origin = card.get('data_origin')
    if origin not in ('synthetic', 'prospective_academic'):
        raise BundleError(f'Bilinmeyen veri kokeni: {origin}')
    if origin == 'prospective_academic':
        if not academic_allowed(registry):
            raise DataSourceError('Akademik deney izni kapali; gercek veri modeli kullanilamaz.')
        exp = card.get('expires_at')
        now = now or datetime.now(timezone.utc)
        if not exp or now >= datetime.fromisoformat(exp.replace('Z', '+00:00')):
            raise BundleError(f'Model suresi doldu ({exp}); toplayici saklama suresiyle birlikte silinmeli.')
    path = model_dir / card.get('bundle_file', 'bundle.joblib')
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != card.get('bundle_sha256'):
        raise BundleError('Model dosyasi karttaki SHA256 ile eslesmiyor; yuklenmedi.')
    import joblib   # only our own, hash-verified file is unpickled
    bundle = joblib.load(path)
    return card, bundle


# --------------------------------------------------------------------------- candidates
def umbrella_of(topic, meta):
    if topic in UMBRELLA:
        return topic
    tags = [str(t).lower() for t in (meta.get('hashtags') or [])] if isinstance(meta.get('hashtags'), list) else \
        [t.strip(" '[]").lower() for t in str(meta.get('hashtags', '')).split(',')]
    for t in tags:
        if t in HASHTAG_UMBRELLA:
            return HASHTAG_UMBRELLA[t]
    return 'Science'


def content_items():
    """Producible topics with their real title/metadata (no LLM, from the curated briefs)."""
    sg = _load('script_gen_38', '10_script_generation.py')
    items = []
    for topic, meta in sg.BRIEFS.items():
        tags = meta.get('hashtags') or []
        if isinstance(tags, str):
            tags = [t.strip(" '[]") for t in tags.split(',') if t.strip(" '[]")]
        items.append({'topic_key': topic, 'title': meta.get('title') or topic, 'umbrella': umbrella_of(topic, meta),
                      'category_id': str(meta.get('category_id') or '28'), 'n_tags': len(tags)})
    return items


def produced_topics(path=HISTORY):
    out = set()
    try:
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            try:
                t = json.loads(line).get('topic')
            except ValueError:
                continue
            if t:
                out.add(t)
    except OSError:
        pass
    return out


def plan_settings():
    prof = _json(PROFILES, {})
    active = (prof.get('profiles') or {}).get(prof.get('active_profile') or '', {})
    durations = [float(s) for s in (active.get('target_seconds') or [20, 25])]
    hours = [int(h.split(':')[0]) for h in ((_json(UPLOAD_POLICY, {}).get('schedule') or {}).get('hours_tsi') or ['10:00', '14:00', '18:00'])]
    return durations, hours


def build_candidates(items, durations, hours, exclude=(), day=None):
    """Rows with the RAW columns 37.features() expects, one per (content, duration, slot)."""
    import pandas as pd
    day = day or (datetime.now(TSI) + timedelta(days=1)).date()
    rows = []
    for it in items:
        if it['topic_key'] in exclude:
            continue
        for d in durations:
            for h in hours:
                pub = datetime(day.year, day.month, day.day, h, 0, tzinfo=TSI).astimezone(timezone.utc)
                rows.append({'video_id': f"cand|{it['topic_key']}|{int(d)}s|{h:02d}", 'channel_id': 'own_channel',
                             'published_at': pub.isoformat(), 'discovered_at': pub.isoformat(), 'topic': it['umbrella'],
                             'title': it['title'], 'tags_json': json.dumps(['x'] * it['n_tags']), 'has_description': 1,
                             'category_id': it['category_id'], 'default_language': 'en', 'default_audio_language': 'en',
                             'duration_seconds': d, 'definition': 'hd', 'caption': 'false', 'made_for_kids': 0,
                             'channel_subscribers': None, 'channel_subscribers_hidden': 0,
                             'topic_key': it['topic_key'], 'slot_tsi': h})
    if not rows:
        raise ValueError('Aday yok (tum icerikler dislandi).')
    return pd.DataFrame(rows)


def support_check(X, support, check_hour=True):
    """Per candidate: which decision features are represented in training data (>= MIN_SUPPORT rows)."""
    import numpy as np
    dur = np.asarray(support['duration_seconds'], dtype=float)
    hrs = np.asarray(support['hour_tsi'], dtype=int)
    vocab = set(support.get('vocabulary', []))
    out = []
    for _, r in X.iterrows():
        dh = np.abs(((hrs - int(r['hour_tsi'])) + 12) % 24 - 12)
        s = {'topic': int(support['topic'].get(r['topic'], 0)),
             'duration': int((np.abs(dur - float(r['duration_seconds'])) <= DURATION_WINDOW).sum()),
             'publish_hour': int((dh <= HOUR_WINDOW).sum()) if check_hour else 'model girdisi degil',
             'language': int(support['lang_group'].get(r['lang_group'], 0)),
             'category': int(support['category_group'].get(r['category_group'], 0))}
        words = r['title'].lower().split()
        s['title_vocab_overlap'] = round(sum(w in vocab for w in words) / max(1, len(words)), 2)
        keys = ('topic', 'duration', 'publish_hour', 'language', 'category') if check_hour else ('topic', 'duration', 'language', 'category')
        missing = [k for k in keys if s[k] < MIN_SUPPORT]
        out.append({'support_counts': s, 'unsupported': missing, 'supported': not missing})
    return out


def predict(bundle, X):
    import numpy as np
    cols = bundle['feature_cols']
    P = np.array([m.predict_proba(X[cols])[:, 1] for m in bundle['classifiers']])
    L = np.array([m.predict(X[cols]) for m in bundle['regressors']])
    return {'p_mean': P.mean(0), 'p_sd': P.std(0), 'logv_mean': L.mean(0), 'logv_sd': L.std(0),
            'views_p10': np.expm1(np.percentile(L, 10, axis=0)), 'views_p90': np.expm1(np.percentile(L, 90, axis=0)),
            'views_expected': np.expm1(L.mean(0))}


# --------------------------------------------------------------------------- decision
def heuristic_choice(topic_keys, exclude=()):
    """What the CURRENT production engine (27) would choose now, computed read-only (no files written)."""
    engine = _load('decision_engine_38', '27_decision_engine.py')
    d = engine.decide(list(topic_keys), engine.load_config(), exclude_topics=list(exclude))
    return {k: d[k] for k in ('decision_type', 'learned', 'topic', 'duration_band', 'insufficient_evidence', 'reasons')}


def decide(card, bundle, items, exclude=(), day=None, heuristic=None, hours=None):
    rd = _load('real_dm_38', '37_real_dm.py')
    durations, slot_hours = plan_settings()
    hours = list(hours) if hours else slot_hours
    timed = uses_time(bundle['feature_cols'])
    if not timed:
        hours = hours[:1]   # hour is not a model input: one operational slot label, no hour alternatives
    raw = build_candidates(items, durations, hours, exclude, day)
    X = rd.features(raw.assign(h24_views=0.0))
    X['topic_key'] = raw['topic_key'].values
    rd.leakage_check(bundle['feature_cols'])
    sup = support_check(X, card['support'], check_hour=timed)
    pr = predict(bundle, X)
    cands = []
    for i, (_, r) in enumerate(X.iterrows()):
        cands.append({'id': raw['video_id'].iat[i], 'topic_key': r['topic_key'], 'umbrella_topic': r['topic'], 'title': r['title'],
                      'duration_seconds': float(r['duration_seconds']), 'publish_slot_tsi': f"{int(raw['slot_tsi'].iat[i]):02d}:00",
                      'p_success': round(float(pr['p_mean'][i]), 4), 'p_success_sd': round(float(pr['p_sd'][i]), 4),
                      'expected_h24_views': int(round(float(pr['views_expected'][i]))),
                      'views_p10_p90': [int(round(float(pr['views_p10'][i]))), int(round(float(pr['views_p90'][i])))],
                      **sup[i]})
    ok = [c for c in cands if c['supported']]
    key = lambda c: (c['p_success'], c['expected_h24_views'])  # noqa: E731
    origin = card['data_origin']
    report = {
        'schema_version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'mode': 'shadow' if origin != 'synthetic' else 'simulation_synthetic',
        'data_origin': origin,
        'WARNING': ('SENTETIK model: yontem gosterimidir; gercek veriden ogrenilmis DEGILDIR ve uretimi etkileyemez.'
                    if origin == 'synthetic' else None),
        'model': {'classifier': card['classifier'], 'regressor': card['regressor'], 'params': card['params'],
                  'members': card['members'], 'feature_set': card['feature_set'], 'bundle_sha256': card['bundle_sha256'],
                  'created_at': card.get('created_at'), 'expires_at': card.get('expires_at'), 'threshold_views': card.get('threshold')},
        'model_metrics': {'test_temporal_channel_disjoint': card['test_metrics_temporal_channel_disjoint'],
                          'verdict_content_only': card.get('verdict_content_only'),
                          'group_cv_beats_baselines': card.get('group_cv_beats_baselines'),
                          'eligible_for_activation_request': card.get('eligible_for_activation_request')},
        'candidate_space': {'contents': len({c['topic_key'] for c in cands}), 'durations_seconds': durations,
                            'publish_slots_tsi': hours, 'total': len(cands), 'supported': len(ok),
                            'time_independent_model': not timed,
                            'publish_time_role': ('operasyonel zamanlama (10/14/18 TSI); model girdisi ve destek kontrolu degil'
                                                  if not timed else 'model girdisi; destek kontrolu yapilir'),
                            'not_candidate_features': {'weekday': 'egitim verisinde temsil yok (3 gun) -> ogrenilmis iddia yok',
                                                       'channel_size': 'karar modeli kullanmaz (content_only)'}},
        'candidates': sorted(cands, key=key, reverse=True),
    }
    if ok:
        ok.sort(key=key, reverse=True)
        best = ok[0]
        second = ok[1] if len(ok) > 1 else None
        margin = round(best['p_success'] - second['p_success'], 4) if second else None
        unc = round(max(best['p_success_sd'], second['p_success_sd'] if second else 0), 4)
        trustworthy = bool(card.get('eligible_for_activation_request'))
        report['choice'] = {
            'id': best['id'], 'topic_key': best['topic_key'], 'umbrella_topic': best['umbrella_topic'], 'title': best['title'],
            'duration_seconds': best['duration_seconds'], 'publish_slot_tsi': best['publish_slot_tsi'],
            'p_success': best['p_success'], 'expected_h24_views': best['expected_h24_views'], 'views_p10_p90': best['views_p10_p90'],
            'margin_vs_runner_up': margin, 'ensemble_sd': unc,
            'margin_exceeds_uncertainty': bool(margin is not None and margin > unc),
            'decision_kind': ('learned_shadow' if origin != 'synthetic' else 'synthetic_demo'),
            'learned_from_real_data': origin != 'synthetic',
            'model_reliable': trustworthy,
            'rationale': [f"Desteklenen {len(ok)} aday icinde en yuksek P(h24 >= {card.get('threshold')})."]
            + ([f'Ikinciyle fark {margin} <= topluluk sapmasi {unc}: fark istatistiksel olarak belirsiz.'] if margin is not None and margin <= unc else [])
            + ([] if trustworthy else ['Model on-tanimli kabul testini gecmedi: sonuc guvenilirlik onayi tasimaz. Golge modunda uretimi etkilemez; deneysel aktif modda sinirli uretim kararinda kullanilabilir.'])}
    else:
        report['choice'] = None
        report['fallback'] = 'Desteklenen aday yok: ogrenilmis karar verilmez; sezgisel motor gecerli.'
    report['unsupported_candidates'] = sum(1 for c in cands if not c['supported'])
    report['unsupported_reasons'] = sorted({m for c in cands for m in c['unsupported']})
    if heuristic is not None:
        h = dict(heuristic)
        if report['choice']:
            same = [c for c in cands if c['topic_key'] == h['topic']]
            h_best = max(same, key=key) if same else None
            h['learned_rank_of_heuristic_topic'] = (1 + [c['topic_key'] for c in report['candidates']].index(h['topic'])) if same else None
            h['learned_p_success_for_heuristic_topic'] = h_best['p_success'] if h_best else None
            h['same_topic_as_learned'] = h['topic'] == report['choice']['topic_key']
        report['heuristic_engine'] = h
    report['production_effect'] = ('YOK. Golge mod: uretim sezgisel motorla devam eder; bu secim yalniz kaydedilir.'
                                   if origin != 'synthetic' else 'YOK. Sentetik gosterim.')
    return report


# --------------------------------------------------------------------------- outputs
def to_markdown(rep, top=12):
    L = [f"# Karar simulasyonu ({rep['mode']})", '']
    if rep.get('WARNING'):
        L += [f"**{rep['WARNING']}**", '']
    m, mm = rep['model'], rep['model_metrics']
    t = mm['test_temporal_channel_disjoint']
    L += ['## Model', '',
          f"- {m['classifier']} {m['params']['cls']} + {m['regressor']} {m['params']['reg']}, {m['members']} uyeli kanal-bootstrap toplulugu, "
          f"ozellik seti {m['feature_set']}; sha256 {m['bundle_sha256'][:12]}; gecerlilik {m['expires_at']}",
          f"- Test (zamansal + kanal ayrik): PR-AUC {t['classification']['pr_auc']:.3f}, ROC-AUC {t['classification']['roc_auc']:.3f}, "
          f"F1 {t['classification']['f1']:.3f}, MCC {t['classification']['mcc']:.3f}; MAE(log) {t['regression_log']['mae']:.3f}, R2 {t['regression_log']['r2']:.3f}",
          f"- On-tanimli kabul testi: {(mm.get('verdict_content_only') or {}).get('classification')}; "
          f"{(mm.get('verdict_content_only') or {}).get('regression')}; kanal CV temelden iyi: {mm.get('group_cv_beats_baselines')}",
          f"- Aktivasyon talebine uygun: **{mm.get('eligible_for_activation_request')}**", '']
    cs = rep['candidate_space']
    L += ['## Aday uzayi', '', f"{cs['contents']} icerik x sure {cs['durations_seconds']} sn x slot {cs['publish_slots_tsi']} TSI = {cs['total']} aday; "
          f"verilerde temsil edilen: {cs['supported']}. Temsil edilmeyen ozellikler: {rep['unsupported_reasons']}.",
          f"Aday olmayan: {cs['not_candidate_features']}", '',
          '| # | icerik (konu) | sure | slot | P(basari) ± sd | beklenen h24 (p10-p90) | temsil |', '|---|---|---|---|---|---|---|']
    for i, c in enumerate(rep['candidates'][:top], 1):
        L.append(f"| {i} | {c['topic_key']} ({c['umbrella_topic']}) | {c['duration_seconds']:g} | {c['publish_slot_tsi']} | "
                 f"{c['p_success']:.3f} ± {c['p_success_sd']:.3f} | {c['expected_h24_views']} ({c['views_p10_p90'][0]}-{c['views_p10_p90'][1]}) | "
                 f"{'evet' if c['supported'] else 'HAYIR: ' + ','.join(c['unsupported'])} |")
    L += ['', f"(Tum {cs['total']} aday: candidates.csv)", '', '## Secim', '']
    ch = rep.get('choice')
    if ch:
        L += [f"- **{ch['topic_key']}** — \"{ch['title']}\", {ch['duration_seconds']:g} sn, slot {ch['publish_slot_tsi']} TSI",
              f"- P(basari) {ch['p_success']:.3f}, beklenen h24 {ch['expected_h24_views']} ({ch['views_p10_p90'][0]}-{ch['views_p10_p90'][1]})",
              f"- Karar turu: {ch['decision_kind']}; gercek veriden ogrenildi: {ch['learned_from_real_data']}; model guvenilir: {ch['model_reliable']}",
              f"- Ikinciyle fark {ch['margin_vs_runner_up']} / belirsizlik {ch['ensemble_sd']} -> fark belirsizlikten buyuk: {ch['margin_exceeds_uncertainty']}"]
        L += [f'- {r}' for r in ch['rationale']]
    else:
        L += [f"- {rep.get('fallback')}"]
    h = rep.get('heuristic_engine')
    if h:
        L += ['', '## Mevcut sezgisel motorla karsilastirma', '',
              f"- Sezgisel secim: {h['topic']} / bant {h['duration_band']} ({h['decision_type']}, ogrenilmis: {h['learned']})",
              f"- Ogrenen motorun bu konuya verdigi sira: {h.get('learned_rank_of_heuristic_topic')}, P {h.get('learned_p_success_for_heuristic_topic')}; "
              f"ayni konu: {h.get('same_topic_as_learned')}"]
    L += ['', '## Uretime etkisi', '', rep['production_effect']]
    if rep.get('handoff'):
        L += ['', '## Uretime aktarim (elle, istege bagli)', '', f"- Strateji dosyasi: {rep['handoff']['strategy_file']}",
              f"- Komut: `{rep['handoff']['command']}`", f"- {rep['handoff']['note']}"]
    return '\n'.join(L)


def write_report(rep, out_dir):
    import pandas as pd
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ch = rep.get('choice')
    if ch and rep['data_origin'] != 'synthetic':
        strategy = {'topic': ch['topic_key'], 'duration_seconds_planned': ch['duration_seconds'], 'publish_slot_tsi': ch['publish_slot_tsi'],
                    'decision_type': 'learned_shadow_simulation', 'method': '38_learned_decision.py (golge)', 'model_sha256': rep['model']['bundle_sha256']}
        (out_dir / 'handoff_strategy_input.json').write_text(json.dumps(strategy, indent=2, ensure_ascii=False), encoding='utf-8')
        rep['handoff'] = {'strategy_file': str(out_dir / 'handoff_strategy_input.json'),
                          'command': f'python auto_shorts.py prepare --topic "{ch["topic_key"]}"',
                          'note': ('Bu komut elle calistirilirsa karar manual_override olarak kaydedilir; senaryo/ses/gorsel/montaj/yukleme '
                                   'hatti mevcut haliyle (20-25 sn profil, private yukleme sinirlari) calisir. Otonom zamanlayici degismez.')}
    elif ch:
        rep['handoff'] = {'strategy_file': '(sentetik: uretilmez)', 'command': '(sentetik model uretime aktarilamaz)',
                          'note': 'Sentetik gosterim yalniz yontemi anlatir.'}
    (out_dir / 'decision_report.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    (out_dir / 'decision_report.md').write_text(to_markdown(rep), encoding='utf-8')
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in c.items()} for c in rep['candidates']]).to_csv(
        out_dir / 'candidates.csv', index=False)
    return out_dir


def simulate(source='real', model_dir=None, out_dir=None, include_produced=False, train_synthetic_if_missing=True, log=print):
    if model_dir is None:
        try:
            model_dir = find_bundle(source)
        except BundleError:
            if source != 'synthetic' or not train_synthetic_if_missing:
                raise
            log('Sentetik model yok; sentetik deney calistiriliyor (~2 dk)...')
            rd = _load('real_dm_sim', '37_real_dm.py')
            out, _ = rd.run('synthetic', log=log)
            model_dir = out / 'decision_model'
    card, bundle = load_bundle(model_dir)
    items = content_items()
    exclude = set() if include_produced else produced_topics()
    exclude &= {i['topic_key'] for i in items}
    try:
        heur = heuristic_choice([i['topic_key'] for i in items], exclude)
    except Exception as exc:  # noqa: BLE001  (comparison is informative only)
        heur = {'error': str(exc)[:200], 'topic': None, 'duration_band': None, 'decision_type': None, 'learned': None}
    rep = decide(card, bundle, items, exclude, heuristic=heur)
    rep['excluded_already_produced'] = sorted(exclude)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out_dir = Path(out_dir) if out_dir else SIM_OUT / f'{stamp}_{source}'
    write_report(rep, out_dir)
    return rep, out_dir


# --------------------------------------------------------------------------- experimental active (one run, opt-in)
EXPERIMENTAL_OUT = ROOT / 'outputs' / 'decision' / 'learned_experimental'


def duration_band(seconds):
    s = float(seconds)
    return '1-15' if s <= 15 else '16-30' if s <= 30 else '31-45' if s <= 45 else '46-60'


def expected_publish_hour(now=None):
    """Hour (TSI) the video will realistically be published: production ~10-20 min, upload right after."""
    t = (now or datetime.now(timezone.utc)).astimezone(TSI) + timedelta(minutes=20)
    return t.hour, t.date()


def experimental_decision(topic_keys, exclude=None, model_dir=None, out_dir=EXPERIMENTAL_OUT, now=None):
    """ONE explicitly requested run (`auto_shorts.py run --learned-experimental`): the learned model picks the
    content. The autopilot is NOT changed. If the model failed the pre-declared acceptance test the decision is
    labelled insufficient_evidence (it is an experiment, not a validated learned policy). Raises if no real
    model / permission / supported candidate: never falls back silently."""
    model_dir = model_dir or find_bundle('real')
    card, bundle = load_bundle(model_dir)
    if card.get('data_origin') != 'prospective_academic':
        raise BundleError('Deneysel aktif karar yalniz gercek (akademik izinli) modelle yapilir; sentetik model kullanilamaz.')
    keys = set(topic_keys)
    items = [i for i in content_items() if i['topic_key'] in keys]
    excl = (set(exclude or ()) | produced_topics()) & {i['topic_key'] for i in items}   # no repeats
    hour, day = expected_publish_hour(now)
    rep = decide(card, bundle, items, excl, day=day, hours=[hour])
    ch = rep.get('choice')
    if not ch:
        raise BundleError(f'Egitim verisinde temsil edilen aday yok (temsil edilmeyen: {rep.get("unsupported_reasons")}); '
                          'ogrenilmis karar verilmedi.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    rep['mode'] = 'experimental_active_single_run'
    rep['production_effect'] = 'Bu tek calismanin icerik secimi ogrenen modelden geldi; otonom zamanlayici degismedi.'
    write_report(rep, Path(out_dir) / stamp)
    reliable = bool(ch['model_reliable'])
    return {'schema_version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'decision_type': 'learned_experimental', 'learned': True, 'insufficient_evidence': not reliable,
            'experimental': True, 'model_reliable': reliable, 'planned_duration_seconds': ch['duration_seconds'],
            'expected_publish_hour_tsi': ch['publish_slot_tsi'],
            'topic': ch['topic_key'], 'duration_band': duration_band(ch['duration_seconds']), 'seed': None,
            'reasons': [f"Deneysel aktif: ogrenen model {len(rep['candidates'])} aday icinden secti (P={ch['p_success']}).",
                        *ch['rationale'],
                        'Planlanan sure senaryo/ses/montaja aktarilir (kesin sinir <=25 sn korunur); yayin saati gercek uretim saatinden turetilir, gecmis saat kaydedilmez.'],
            'evidence': {'p_success': ch['p_success'], 'expected_h24_views': ch['expected_h24_views'],
                         'margin_vs_runner_up': ch['margin_vs_runner_up'], 'ensemble_sd': ch['ensemble_sd'],
                         'planned_duration_seconds': ch['duration_seconds'], 'suggested_slot_tsi': ch['publish_slot_tsi'],
                         'model_sha256': card['bundle_sha256'], 'model_reliable': reliable,
                         'report': str(Path(out_dir) / stamp / 'decision_report.json')},
            'sources_not_used': [], 'llm_used': False, 'excluded_topics': sorted(excl)}


# --------------------------------------------------------------------------- shadow hook
def learned_mode(cfg_path=DECISION_CFG):
    mode = (_json(cfg_path, {}) or {}).get('learned_mode', 'shadow')
    return mode if mode in MODES else 'shadow'   # unknown values (e.g. 'active') -> shadow


MODES = ('off', 'shadow', 'learned_experimental')


def set_mode(mode, cfg_path=DECISION_CFG):
    if mode not in MODES:
        raise ValueError(f'mod: {MODES}')
    cfg = _json(cfg_path, {})
    cfg['learned_mode'] = mode
    cfg['learned_mode_note'] = ('off | shadow | learned_experimental. learned_experimental: icerik/sure ogrenen modelden '
                                '(deneysel, model_reliable=false), hata/temsil yoksa sezgisel yedek. Kabul kriterleri degismedi.')
    Path(cfg_path).write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return mode


def shadow(decision, out_dir=SHADOW_OUT, log=print):
    """Called from auto_shorts.prepare AFTER the production decision. Never raises, never changes it."""
    try:
        if learned_mode() == 'off':
            return None
        try:
            model_dir = find_bundle('real')
        except BundleError as exc:
            return _shadow_log({'status': 'no_model', 'reason': str(exc)[:200]}, decision, out_dir)
        card, bundle = load_bundle(model_dir)
        items = content_items()
        exclude = set(decision.get('excluded_topics') or []) & {i['topic_key'] for i in items}
        heur = {k: decision.get(k) for k in ('decision_type', 'learned', 'topic', 'duration_band', 'insufficient_evidence')}
        rep = decide(card, bundle, items, exclude, heuristic=heur)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / f'shadow_{stamp}.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
        ch = rep.get('choice') or {}
        return _shadow_log({'status': 'ok', 'learned_topic': ch.get('topic_key'), 'learned_slot': ch.get('publish_slot_tsi'),
                            'learned_duration': ch.get('duration_seconds'), 'p_success': ch.get('p_success'),
                            'model_reliable': ch.get('model_reliable'), 'same_topic': (rep.get('heuristic_engine') or {}).get('same_topic_as_learned'),
                            'report': f'shadow_{stamp}.json'}, decision, out_dir)
    except Exception as exc:  # noqa: BLE001  shadow mode must never break production
        try:
            return _shadow_log({'status': 'error', 'reason': f'{type(exc).__name__}: {str(exc)[:200]}'}, decision, out_dir)
        except Exception:  # noqa: BLE001
            return None


def _shadow_log(row, decision, out_dir):
    row = dict(row, created_at_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
               production_topic=decision.get('topic'), production_band=decision.get('duration_band'),
               production_decision_type=decision.get('decision_type'))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with (Path(out_dir) / 'shadow_log.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return row


def main():
    p = argparse.ArgumentParser(description='Ogrenen karar motoru: tek komut karar simulasyonu (golge mod)')
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('simulate')
    s.add_argument('--source', choices=('real', 'synthetic'), default='real')
    s.add_argument('--model-dir', type=Path, default=None)
    s.add_argument('--out', type=Path, default=None)
    s.add_argument('--include-produced', action='store_true', help='Daha once uretilen konulari da aday yap')
    s.add_argument('--top', type=int, default=12)
    m = sub.add_parser('mode', help='Karar modu: goster veya --set off|shadow|learned_experimental')
    m.add_argument('--set', choices=MODES, default=None)
    args = p.parse_args()
    if args.cmd == 'mode':
        if args.set:
            set_mode(args.set)
        print('learned_mode:', learned_mode())
        return 0
    try:
        rep, out = simulate(args.source, args.model_dir, args.out, args.include_produced)
    except (BundleError, DataSourceError) as exc:
        print('KARAR SIMULASYONU CALISMADI:', exc)
        return 2
    print(to_markdown(rep, args.top))
    print('\nRapor:', out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
