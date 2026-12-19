"""Read-only data layer of the Streamlit dashboard (app/streamlit_app.py).

Only READS project outputs (JSON, CSV, PNG, MP4, text). It never writes, deletes, uploads, starts a process or
calls a network service, and it never opens secrets/, .env, OAuth tokens or API keys. Synthetic or demo outputs
are labelled as such; nothing is invented when a file is missing (functions return None / empty lists).
Kept free of Streamlit so it can be unit-tested without it.
"""
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
FORBIDDEN_PARTS = ('secrets', '.env', 'token', 'oauth', 'client_secret', 'credential', '.dpapi')
CLS_METRICS = ('pr_auc', 'roc_auc', 'macro_f1', 'balanced_accuracy', 'mcc', 'brier', 'f1', 'accuracy')
TAIL_LINES = 40


# ------------------------------------------------------------------------------------------- basics
def safe_path(path, root=ROOT) -> Path | None:
    """Resolved path inside the project and outside any secret location; None otherwise."""
    try:
        p = Path(path).resolve()
        p.relative_to(Path(root).resolve())
    except (OSError, ValueError):
        return None
    low = str(p).lower().replace('\\', '/')
    if any(part in low for part in FORBIDDEN_PARTS):
        return None
    return p


def read_json(path, root=ROOT):
    p = safe_path(path, root)
    if p is None or not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return None


def read_text(path, root=ROOT, tail=None):
    p = safe_path(path, root)
    if p is None or not p.is_file():
        return None
    try:
        text = p.read_text(encoding='utf-8-sig', errors='replace')
    except OSError:
        return None
    if tail:
        return '\n'.join(text.splitlines()[-tail:])
    return text


def read_csv(path, root=ROOT, limit=None):
    p = safe_path(path, root)
    if p is None or not p.is_file():
        return []
    try:
        with open(p, newline='', encoding='utf-8-sig') as s:
            rows = []
            for i, row in enumerate(csv.DictReader(s)):
                if limit is not None and i >= limit:
                    break
                rows.append(row)
            return rows
    except (OSError, csv.Error):
        return []


def read_jsonl(path, root=ROOT):
    text = read_text(path, root)
    out = []
    for line in (text or '').splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def is_synthetic(name, meta=None) -> bool:
    origin = str((meta or {}).get('data_origin') or '').lower()
    n = str(name).lower()
    # data_origin decides; a folder name only counts when it says 'synthetic' (e.g. '..._real_demo' is real data)
    return 'synthetic' in n or 'synthetic' in origin or 'sentetik' in origin or 'demo' in origin


# ------------------------------------------------------------------------------------------- status
def git_head(root=ROOT):
    """HEAD commit read from .git files (no git process)."""
    git = Path(root) / '.git'
    head = read_text(git / 'HEAD', root)
    if not head:
        return None
    head = head.strip()
    if head.startswith('ref:'):
        ref = head.split(' ', 1)[1].strip()
        sha = read_text(git / ref, root)
        if sha:
            return {'branch': ref.rsplit('/', 1)[-1], 'commit': sha.strip()[:7]}
        for line in (read_text(git / 'packed-refs', root) or '').splitlines():
            if line.endswith(' ' + ref):
                return {'branch': ref.rsplit('/', 1)[-1], 'commit': line[:7]}
        return {'branch': ref.rsplit('/', 1)[-1], 'commit': None}
    return {'branch': None, 'commit': head[:7]}


def project_status_excerpt(root=ROOT, max_chars=6000):
    text = read_text(Path(root) / 'PROJECT_STATUS.md', root)
    return text[:max_chars] if text else None


def decision_config(root=ROOT):
    """Non-secret keys of config/decision.json."""
    cfg = read_json(Path(root) / 'config' / 'decision.json', root) or {}
    keep = ('learned_mode', 'own_channel_feedback_allowed', 'own_channel_training_allowed')
    return {k: cfg.get(k) for k in keep if k in cfg}


# ------------------------------------------------------------------------------------------- experiments
def experiments(root=ROOT, include_synthetic=False):
    """Experiment folders with meta (newest first). Real academic DM runs first-class; synthetic labelled."""
    base = Path(root) / 'outputs' / 'experiments'
    out = []
    if not base.is_dir():
        return out
    def _age(p):
        m = p / 'meta.json'
        return m.stat().st_mtime if m.is_file() else p.stat().st_mtime
    for d in sorted((p for p in base.iterdir() if p.is_dir()), key=_age, reverse=True):
        meta = read_json(d / 'meta.json', root) or {}
        syn = is_synthetic(d.name, meta)
        if syn and not include_synthetic:
            continue
        out.append({'name': d.name, 'path': d, 'synthetic': syn, 'real_dm': d.name.startswith('real_dm'),
                    'data_origin': meta.get('data_origin'), 'expires_at': meta.get('expires_at'),
                    'code_version': meta.get('code_version'), 'warning': meta.get('WARNING')})
    return out


def figures(exp_dir, prefix='', root=ROOT):
    d = Path(exp_dir) / 'figures'
    return sorted(p for p in d.glob(f'{prefix}*.png') if safe_path(p, root)) if d.is_dir() else []


def tables(exp_dir):
    d = Path(exp_dir) / 'tables'
    return sorted(d.glob('*.csv')) if d.is_dir() else []


def _fmt(cell):
    if isinstance(cell, dict) and 'mean' in cell:
        m, s = cell.get('mean'), cell.get('sd')
        if m is None:
            return None
        return f'{m:.3f} ± {s:.3f}' if isinstance(s, (int, float)) else f'{m:.3f}'
    return cell


def comparison_rows(step, task='classification', metrics=CLS_METRICS):
    """[{feature_set, model, metric...}] from step_group.json / step_temporal.json summary_test."""
    rows = []
    for fset, block in ((step or {}).get('feature_sets') or {}).items():
        summ = ((block or {}).get('summary_test') or {}).get(task) or {}
        for model, vals in summ.items():
            row = {'feature_set': fset, 'model': model}
            names = metrics if task == 'classification' else [k for k in vals if k != 'prevalence']
            for m in names:
                if m in vals:
                    row[m] = _fmt(vals[m])
            rows.append(row)
    return rows


def model_card(exp_dir):
    card = read_json(Path(exp_dir) / 'decision_model' / 'model_card.json')
    if not card:
        return None
    keep = ('created_at', 'feature_set', 'classifier', 'regressor', 'time_independent', 'operational_time',
            'verdict_content_only', 'verdict_full', 'verdict_decision_set', 'decision_feature_set',
            'group_cv_beats_baselines', 'eligible_for_activation_request', 'activation', 'bundle_sha256',
            'threshold', 'expires_at', 'code_version', 'mode')
    return {k: card.get(k) for k in keep if k in card}


# ------------------------------------------------------------------------------------------- decisions
def _count(value):
    return value if isinstance(value, int) else len(value or [])


def decision_reports(root=ROOT):
    """Learned-experimental (production) and simulation decision reports, newest first."""
    out = []
    for kind, base in (('deneysel_aktif', Path(root) / 'outputs' / 'decision' / 'learned_experimental'),
                       ('simulasyon', Path(root) / 'outputs' / 'decision_sim')):
        if not base.is_dir():
            continue
        for d in sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True):
            rep = read_json(d / 'decision_report.json', root)
            if not rep:
                continue
            out.append({'kind': kind, 'name': d.name, 'path': d,
                        'synthetic': is_synthetic(d.name, rep), 'created_at': rep.get('created_at_utc'),
                        'mode': rep.get('mode'), 'choice': rep.get('choice'), 'warning': rep.get('WARNING'),
                        'n_candidates': _count(rep.get('candidates')),
                        'unsupported': _count(rep.get('unsupported_candidates'))})
    return out


# ------------------------------------------------------------------------------------------- jobs / videos
def jobs(root=ROOT):
    base = Path(root) / 'outputs' / 'jobs'
    out = []
    if not base.is_dir():
        return out
    for d in sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True):
        job = read_json(d / 'job.json', root)
        if not job:
            continue
        draft = read_json(d / 'video_script_draft.json', root) or {}
        dec = draft.get('decision') or read_json(d / 'decision.json', root) or {}
        rep = read_json(d / 'motion_render_report.json', root) or {}
        up = job.get('upload') or {}
        fail = job.get('failure') or {}
        mp4 = d / 'shorts.mp4'
        out.append({'job_id': job.get('job_id') or d.name, 'status': job.get('status'), 'topic': job.get('topic'),
                    'title': job.get('title'), 'decision_type': dec.get('decision_type') or job.get('decision_type'),
                    'learned_fallback': bool(dec.get('learned_fallback')),
                    'planned_seconds': dec.get('planned_duration_seconds'),
                    'duration_seconds': rep.get('duration_seconds'), 'privacy': up.get('privacy') or job.get('privacy'),
                    'video_id': up.get('video_id'), 'uploaded_at': up.get('uploaded_at'),
                    'failure_step': fail.get('step'), 'failure_category': fail.get('category'),
                    'mp4': mp4 if mp4.is_file() else None, 'created_at': job.get('created_at_utc')})
    return out


def feedback(root=ROOT):
    base = Path(root) / 'outputs' / 'feedback'
    return {'summary': read_json(base / 'ledger_summary.json', root), 'rows': read_jsonl(base / 'ledger.jsonl', root),
            'training_candidates': read_csv(base / 'own_training_candidates.csv', root)}


# ------------------------------------------------------------------------------------------- automation
def run_reports(root=ROOT, limit=30):
    """autopilot_*.json run reports (the *_hw.csv timelines are separate), newest first."""
    base = Path(root) / 'outputs' / 'automation' / 'runs'
    if not base.is_dir():
        return []
    out = []
    for p in sorted(base.glob('autopilot_*.json'), key=lambda p: p.name, reverse=True)[:limit]:
        r = read_json(p, root) or {}
        hw = p.with_name(p.stem + '_hw.csv')
        out.append({'file': p.name, 'started_at': r.get('started_at_utc'), 'result': r.get('result'),
                    'stop_code': r.get('stop_code'), 'scheduled': r.get('scheduled'),
                    'jobs': len(r.get('jobs') or []), 'hw_csv': hw if hw.is_file() else None})
    return out


def hw_timeline(hw_csv, root=ROOT):
    rows = read_csv(hw_csv, root)
    out = []
    for r in rows:
        try:
            t = float(r.get('t_seconds'))
        except (TypeError, ValueError):
            continue
        rec = {'t_seconds': t}
        for k in ('gpu_temp_c', 'ram_available_mb', 'vram_used_mib', 'power_w'):
            try:
                rec[k] = float(r[k]) if r.get(k) not in (None, '') else None
            except ValueError:
                rec[k] = None
        out.append(rec)
    return out


def automation_status(root=ROOT):
    a = Path(root) / 'outputs' / 'automation'
    return {'last_run': read_text(a / 'LAST_RUN.txt', root),
            'scheduler_check': read_text(a / 'SCHEDULER_CHECK.txt', root, tail=15),
            'attention': read_text(a / 'ATTENTION.txt', root, tail=15),
            'autonomy_state': read_json(a / 'autonomy_state.json', root),
            'thermal_state': read_json(a / 'thermal_state.json', root),
            'stop_file': (Path(root) / 'STOP').exists() or (a / 'STOP').exists()}


def collector_counts(root=ROOT):
    """Row counts from the collector DB, opened READ-ONLY (no data rows are returned)."""
    db = safe_path(Path(root) / 'data' / 'prospective' / 'collector.sqlite', root)
    if db is None or not db.is_file():
        return None
    try:
        con = sqlite3.connect(f'file:{db.as_posix()}?mode=ro', uri=True, timeout=2)
    except sqlite3.Error:
        return None
    try:
        names = [r[0] for r in con.execute("select name from sqlite_master where type='table'")]
        return {n: con.execute(f'select count(*) from "{n}"').fetchone()[0] for n in names}
    except sqlite3.Error:
        return None
    finally:
        con.close()
