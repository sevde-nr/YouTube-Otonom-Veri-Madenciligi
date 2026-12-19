"""Feedback ledger: links every uploaded video of OUR channel to the decision and production that made it.

Per video: video id, job id, topic, planned and measured duration, format (scene engines), visual profile, voice,
decision method (learned_experimental / learned_model / own_channel_bandit / heuristic_exploration /
manual_override, plus a learned_fallback reason when the learned engine was tried and the heuristic decided),
model version and its predictions (only when a learned model decided), production and upload times, privacy,
permitted performance measurements, prediction - outcome comparison.

Rules:
  * PRIVATE videos have no audience: their 0 views are NOT an outcome. label_eligible=false, success=null,
    never counted by the decision engine's own-channel bandit (27 also skips them).
  * Performance numbers are only attached when own-channel feedback use is enabled (config/decision.json
    own_channel_feedback_allowed) AND the video is public; no metric is invented or imputed.
  * A label (success = h24 views >= 1000, the same target as 37_real_dm) exists only for a PUBLIC video with a
    real snapshot taken 18-30 h after publication. Prediction errors are computed only for such rows.
  * No automatic retraining or model promotion happens here. own_training_candidates.csv only PREPARES
    label-eligible rows in 37's raw schema; using them for training needs own_channel_training_allowed=true in
    config/decision.json, enough labels, and a manual 37 run.

  python src/34_feedback_ledger.py   -> outputs/feedback/ledger.jsonl, ledger_summary.json, own_outcomes.json,
                                        own_training_candidates.csv
"""
from __future__ import annotations

import csv
import io
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / 'outputs' / 'jobs'
OUT = ROOT / 'outputs' / 'feedback'
DECISION_CFG = ROOT / 'config' / 'decision.json'
OWN_SNAPSHOTS = ROOT / 'outputs' / 'youtube_own_snapshots' / 'channel_snapshots_v2.csv'
BANDS = [(1, 15, '1-15'), (16, 30, '16-30'), (31, 45, '31-45'), (46, 60, '46-60')]
# Same target definition as src/37_real_dm.py (THRESHOLD, H24_AGE_RANGE); kept here to avoid importing pandas.
SUCCESS_THRESHOLD_H24 = 1000
H24_AGE_RANGE = (18.0, 30.0)
HARD_MAX_SECONDS = 25.0
MIN_LABELS_FOR_RETRAINING = 30
LEARNED_TYPES = ('learned_model', 'learned_experimental')
TRAINING_COLUMNS = ['video_id', 'source', 'job_id', 'topic', 'title', 'published_at', 'duration_seconds',
                    'default_audio_language', 'h24_views', 'h24_age_hours', 'h24_measured_at', 'h24_status', 'success',
                    'decision_type', 'model_version', 'predicted_success_probability', 'predicted_h24_views']


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _ts(value):
    try:
        t = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _num(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def band_of(seconds):
    if seconds is None:
        return None
    s = round(float(seconds))
    for lo, hi, name in BANDS:
        if lo <= s <= hi:
            return name
    return '60+'


def public_snapshots(video_id, snapshots=OWN_SNAPSHOTS):
    """All ok snapshots of a PUBLIC own-channel video, oldest first (real rows only)."""
    if not Path(snapshots).is_file():
        return []
    out = []
    with open(snapshots, newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if row.get('video_id') == video_id and row.get('privacy') == 'public' and row.get('status') == 'ok':
                out.append(row)
    return sorted(out, key=lambda r: r['snapshot_at_utc'])


def _measure(row):
    return {'measured_at': row['snapshot_at_utc'], 'views': int(row['view_count'] or 0),
            'likes': int(row['like_count'] or 0), 'comments': int(row['comment_count'] or 0)}


def latest_public_views(video_id, snapshots=OWN_SNAPSHOTS):
    """Most recent own-channel snapshot for a PUBLIC video (None otherwise)."""
    rows = public_snapshots(video_id, snapshots)
    return _measure(rows[-1]) if rows else None


def h24_measurement(video_id, published_at, snapshots=OWN_SNAPSHOTS):
    """The real snapshot closest to 24 h after publication, inside H24_AGE_RANGE; None if there is none."""
    pub = _ts(published_at)
    if pub is None:
        return None
    best = None
    for row in public_snapshots(video_id, snapshots):
        at = _ts(row['snapshot_at_utc'])
        if at is None:
            continue
        age = (at - pub).total_seconds() / 3600
        if H24_AGE_RANGE[0] <= age <= H24_AGE_RANGE[1] and (best is None or abs(age - 24) < abs(best[0] - 24)):
            best = (age, row)
    if best is None:
        return None
    m = _measure(best[1])
    m['age_hours'] = round(best[0], 3)
    m['published_at'] = pub.isoformat()
    return m


def decision_record(dec):
    """Normalised decision method + model prediction (prediction only when a learned model decided)."""
    dtype = dec.get('decision_type')
    learned = dtype in LEARNED_TYPES or (dec.get('learned') is True and dtype not in (None, 'heuristic_exploration'))
    ev = dec.get('evidence') if isinstance(dec.get('evidence'), dict) else {}
    fb = dec.get('learned_fallback') if isinstance(dec.get('learned_fallback'), dict) else None
    prediction = None
    if learned:
        prediction = {'p_success': _num(ev.get('p_success', dec.get('predicted_probability'))),
                      'expected_h24_views': _num(ev.get('expected_h24_views')),
                      'ensemble_sd': _num(ev.get('ensemble_sd')),
                      'margin_vs_runner_up': _num(ev.get('margin_vs_runner_up')),
                      'model_reliable': ev.get('model_reliable', dec.get('model_reliable')),
                      'experimental': bool(dec.get('experimental')),
                      'report': ev.get('report')}
    return {'decision_type': dtype, 'learned': learned,
            'model_version': (dec.get('model_sha256') or ev.get('model_sha256')) if learned else None,
            'prediction': prediction,
            'learned_fallback': ({'reason': str(fb.get('reason') or '')[:300], 'mode': fb.get('mode')} if fb else None)}


def compare_prediction(prediction, h24):
    """Prediction vs real h24 outcome; None unless both exist (never fabricated)."""
    if not prediction or not h24:
        return None
    views = h24['views']
    success = int(views >= SUCCESS_THRESHOLD_H24)
    out = {'actual_h24_views': views, 'actual_success': success, 'age_hours': h24['age_hours']}
    if prediction.get('expected_h24_views') is not None:
        exp = prediction['expected_h24_views']
        out['abs_error_views'] = round(abs(exp - views), 1)
        out['log1p_error'] = round(math.log1p(max(exp, 0)) - math.log1p(views), 4)
    if prediction.get('p_success') is not None:
        out['brier'] = round((prediction['p_success'] - success) ** 2, 4)
        out['predicted_class'] = int(prediction['p_success'] >= 0.5)
        out['class_correct'] = out['predicted_class'] == success
    return out


def entry(job_dir, feedback_allowed=False, snapshots=OWN_SNAPSHOTS):
    job = _read(job_dir / 'job.json') or {}
    up = job.get('upload') or {}
    if job.get('status') != 'uploaded' or not up.get('video_id'):
        return None
    draft = _read(job_dir / 'video_script_draft.json') or {}
    dec = draft.get('decision') or _read(job_dir / 'decision.json') or {}
    rep = _read(job_dir / 'motion_render_report.json') or {}
    plan = _read(job_dir / 'scene_visual_plan.json') or {}
    voice = _read(job_dir / 'voice_track.json') or {}
    engines = Counter(str(s.get('engine') or 'ltx') for s in plan.get('scenes', []))
    privacy = up.get('privacy') or job.get('privacy')
    d = decision_record(dec)
    actual = _num(rep.get('duration_seconds'))
    if actual is None:
        actual = _num(voice.get('duration_seconds'))
    planned = _num(dec.get('planned_duration_seconds'))
    if planned is None and isinstance(dec.get('evidence'), dict):
        planned = _num(dec['evidence'].get('planned_duration_seconds'))
    row = {
        'video_id': up['video_id'], 'job_id': job.get('job_id') or Path(job_dir).name, 'topic': job.get('topic'),
        'title': job.get('title'),
        'duration_seconds': actual, 'duration_band_decided': dec.get('duration_band'),
        'duration_band_actual': band_of(actual),
        'planned_duration_seconds': planned,
        'duration_delta_seconds': round(actual - planned, 3) if actual is not None and planned is not None else None,
        'within_hard_max': (actual <= HARD_MAX_SECONDS) if actual is not None else None,
        'format': {'scene_engines': dict(engines), 'scene_count': rep.get('scene_count'),
                   'visual_mode': rep.get('visual_mode'), 'visual_profile': rep.get('visual_profile')},
        'voice': {k: voice.get(k) for k in ('engine', 'voice', 'speed') if voice.get(k) is not None} or rep.get('voice'),
        'decision_type': d['decision_type'] or job.get('decision_type'),
        'decision_learned': d['learned'],
        'model_version': d['model_version'],
        'predicted_success_probability': d['prediction']['p_success'] if d['prediction'] else None,
        'prediction': d['prediction'],
        'learned_fallback': d['learned_fallback'],
        'produced_at': job.get('queued_at') or job.get('created_at_utc'), 'uploaded_at': up.get('uploaded_at'),
        'privacy': privacy, 'upload_mode': job.get('mode'),
        'production_seconds': round(sum(s.get('seconds', 0) for s in job.get('steps', []) if s.get('status') == 'ok'), 1),
        'h24': None, 'prediction_comparison': None,
    }
    if privacy != 'public':
        row.update(performance_signal=False, label_eligible=False, success=None, measurement=None,
                   label_note='PRIVATE: izleyici yok; 0 izlenme basarisizlik etiketi DEGIL')
    elif not feedback_allowed:
        row.update(performance_signal=False, label_eligible=False, success=None, measurement=None,
                   label_note='own_channel_feedback_allowed=false (politika degerlendirmesi bitmedi)')
    else:
        m = latest_public_views(up['video_id'], snapshots)
        snaps = public_snapshots(up['video_id'], snapshots)
        published = next((r.get('published_at') for r in snaps if r.get('published_at')), None)
        h24 = h24_measurement(up['video_id'], published, snapshots)
        row.update(performance_signal=m is not None, measurement=m, h24=h24, label_eligible=h24 is not None,
                   success=int(h24['views'] >= SUCCESS_THRESHOLD_H24) if h24 else None,
                   label_note=('h24 olcumu var (yayindan 18-30 sa sonra gercek anlik goruntu)' if h24 else
                               'olcum var ama h24 penceresinde degil; etiket uretilmez' if m else 'olcum yok'))
        row['prediction_comparison'] = compare_prediction(d['prediction'], h24)
    row['prediction_error'] = (row['prediction_comparison'] or {}).get('log1p_error')
    return row


def training_candidates(rows):
    """Label-eligible own-channel rows in 37_real_dm's raw schema (h24 counted from publication)."""
    out = []
    for r in rows:
        if not r.get('label_eligible') or not r.get('h24'):
            continue
        h = r['h24']
        pred = r.get('prediction') or {}
        out.append({'video_id': r['video_id'], 'source': 'own_channel', 'job_id': r['job_id'], 'topic': r['topic'],
                    'title': r['title'], 'published_at': h['published_at'], 'duration_seconds': r['duration_seconds'],
                    'default_audio_language': 'en', 'h24_views': h['views'], 'h24_age_hours': h['age_hours'],
                    'h24_measured_at': h['measured_at'], 'h24_status': 'ok', 'success': r['success'],
                    'decision_type': r['decision_type'], 'model_version': r['model_version'],
                    'predicted_success_probability': pred.get('p_success'),
                    'predicted_h24_views': pred.get('expected_h24_views')})
    return out


def retraining_status(cfg, rows):
    eligible = sum(1 for r in rows if r['label_eligible'])
    policy = bool(cfg.get('own_channel_feedback_allowed')) and bool(cfg.get('own_channel_training_allowed'))
    reasons = []
    if not cfg.get('own_channel_feedback_allowed'):
        reasons.append('own_channel_feedback_allowed=false')
    if not cfg.get('own_channel_training_allowed'):
        reasons.append('own_channel_training_allowed=false (kullanici karari gerekir)')
    if eligible < MIN_LABELS_FOR_RETRAINING:
        reasons.append(f'etiket {eligible} < {MIN_LABELS_FOR_RETRAINING}')
    return {'eligible_labels': eligible, 'min_labels': MIN_LABELS_FOR_RETRAINING, 'policy_allows': policy,
            'ready_for_manual_retraining': policy and eligible >= MIN_LABELS_FOR_RETRAINING,
            'blocked_by': reasons, 'automatic': False,
            'note': 'Otomatik yeniden egitim/model terfisi YOK. Hazir olsa bile 37_real_dm elle calistirilir ve '
                    'guvenilirlik kabul testleri gecmeden aktif model degismez.'}


def build(jobs_dir=JOBS, cfg_path=DECISION_CFG, snapshots=OWN_SNAPSHOTS):
    cfg = _read(cfg_path) or {}
    allowed = bool(cfg.get('own_channel_feedback_allowed'))
    rows = [r for d in sorted(Path(jobs_dir).glob('*')) if d.is_dir() and (r := entry(d, allowed, snapshots))]
    compared = [r['prediction_comparison'] for r in rows if r['prediction_comparison']]
    deltas = [abs(r['duration_delta_seconds']) for r in rows if r['duration_delta_seconds'] is not None]
    summary = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'videos': len(rows),
        'by_decision_type': dict(Counter(r['decision_type'] for r in rows)),
        'by_privacy': dict(Counter(r['privacy'] for r in rows)),
        'learned_decisions': sum(1 for r in rows if r['decision_learned']),
        'learned_fallbacks': sum(1 for r in rows if r['learned_fallback']),
        'label_eligible': sum(1 for r in rows if r['label_eligible']),
        'own_channel_feedback_allowed': allowed,
        'prediction_comparisons': len(compared),
        'prediction_metrics': ({'n': len(compared),
                                'mean_abs_log1p_error': round(sum(abs(c['log1p_error']) for c in compared if 'log1p_error' in c)
                                                              / max(1, sum(1 for c in compared if 'log1p_error' in c)), 4),
                                'mean_brier': round(sum(c['brier'] for c in compared if 'brier' in c)
                                                    / max(1, sum(1 for c in compared if 'brier' in c)), 4)}
                               if compared else None),
        'prediction_note': (None if compared else
                            'Tahmin-gercek karsilastirmasi yok: herkese acik + izinli + h24 penceresinde olculmus video yok '
                            '(gizli videolar karsilastirilmaz, sonuc uretilmez).'),
        'duration_plan': {'with_plan': len(deltas),
                          'mean_abs_delta_seconds': round(sum(deltas) / len(deltas), 3) if deltas else None,
                          'over_hard_max': sum(1 for r in rows if r['within_hard_max'] is False)},
        'retraining': retraining_status(cfg, rows),
        'mean_production_seconds': round(sum(r['production_seconds'] for r in rows) / len(rows), 1) if rows else None,
    }
    outcomes = [{'video_id': r['video_id'], 'topic': r['topic'], 'duration_band': r['duration_band_decided'],
                 'privacy': r['privacy'], 'performance_signal': r['performance_signal'], 'success': r['success']} for r in rows]
    return rows, summary, outcomes


def _csv_text(records):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=TRAINING_COLUMNS, lineterminator='\n')
    w.writeheader()
    for rec in records:
        w.writerow({k: rec.get(k) for k in TRAINING_COLUMNS})
    return buf.getvalue()


def write(rows, summary, outcomes, out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in (('ledger.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)),
                       ('ledger_summary.json', json.dumps(summary, indent=2, ensure_ascii=False)),
                       ('own_outcomes.json', json.dumps(outcomes, indent=2, ensure_ascii=False)),
                       ('own_training_candidates.csv', _csv_text(training_candidates(rows)))):
        tmp = out / (name + '.tmp')
        tmp.write_text(text, encoding='utf-8')
        tmp.replace(out / name)


def main():
    rows, summary, outcomes = build()
    write(rows, summary, outcomes)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for r in rows:
        print(f"{r['video_id']} | {r['topic']} | {r['duration_seconds']} sn (plan {r['planned_duration_seconds']}) | "
              f"{r['decision_type']}{' +fallback' if r['learned_fallback'] else ''} | {r['privacy']} | "
              f"etiket: {r['label_eligible']} ({r['label_note']})")
    print('Cikti:', OUT)


if __name__ == '__main__':
    sys.exit(main())
