"""Data-source gate: every module that reads project data calls require_usable(path, purpose).

Fail-closed rules (config/data_sources.json):
  * expired legacy API data and outputs derived from it are refused for every purpose;
  * registered active API sources are allowed only until expires_at, and for 'derived'
    (EDA aggregates, features, labels, training, topic discovery, strategy) only when
    derived_use_allowed is true (YouTube derived-metrics amendment accepted);
  * any unregistered file under data/ is refused.
Paths outside data/ and outputs/ (tests, synthetic temp files) are not restricted here.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'config' / 'data_sources.json'
PURPOSES = {'raw_display', 'quality_check', 'refresh_ids', 'derived', 'academic_experiment'}


class DataSourceError(RuntimeError):
    pass


def _rel(path, root):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return None


def load_registry(path=REGISTRY):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def require_usable(path, purpose, now=None, registry=None, root=ROOT):
    if purpose not in PURPOSES:
        raise ValueError(f'Bilinmeyen amac: {purpose}')
    rel = _rel(path, root)
    if rel is None or not rel.startswith(('data/', 'outputs/')):
        return True
    reg = registry if registry is not None else load_registry()
    now = now or datetime.now(timezone.utc)
    for rule in reg.get('blocked', []):
        if fnmatch(rel, rule['pattern']):
            raise DataSourceError(f'{rel}: {rule["status"]} - {rule["reason"]} Kullanim engellendi (amac: {purpose}).')
    for src in reg.get('sources', []):
        if fnmatch(rel, src['path']):
            expires = datetime.fromisoformat(src['expires_at'].replace('Z', '+00:00'))
            if now >= expires:
                raise DataSourceError(f'{rel}: saklama suresi {src["expires_at"]} tarihinde doldu; silinmeli veya yenilenmeli.')
            if purpose == 'academic_experiment':
                require_academic_allowed(rel, reg)
            if purpose not in src.get('allowed_purposes', []):
                raise DataSourceError(f'{rel}: "{purpose}" amaci izinli degil. Izinli: {src.get("allowed_purposes")}. '
                                      'Turetilmis kullanim YouTube ek politikasi kabul edilmeden acilmaz.')
            return True
    if rel.startswith('data/'):
        raise DataSourceError(f'{rel}: kayitsiz veri kaynagi (config/data_sources.json). Varsayilan: engelli.')
    return True


def derived_allowed(registry=None):
    reg = registry if registry is not None else load_registry()
    return reg.get('policy', {}).get('derived_metrics_allowed') is True


def require_derived_allowed(what, registry=None):
    if not derived_allowed(registry):
        raise DataSourceError(f'{what}: YouTube API verisinden turetilmis metrik/karar uretir; '
                              'policy.derived_metrics_allowed=false oldugu icin engellendi.')
    return True


# --------------------------------------------------------------------------- academic course experiment
# A SEPARATE, default-off permission (config: policy.academic_course_experiment). It is NOT a YouTube
# permission and never flips derived_metrics_allowed: it only allows the local, course-report-only
# experiment the user approved (raw h24 targets, fixed absolute threshold, no growth/like ratios,
# no data sharing, outputs expire with collector retention, learned decisions only in shadow mode).
ACADEMIC_REQUIRED = ('enabled', 'approved_by', 'approved_at', 'scope', 'conditions')


def academic_policy(registry=None):
    reg = registry if registry is not None else load_registry()
    return reg.get('policy', {}).get('academic_course_experiment') or {}


def academic_allowed(registry=None):
    pol = academic_policy(registry)
    return pol.get('enabled') is True and all(pol.get(k) for k in ACADEMIC_REQUIRED)


def require_academic_allowed(what, registry=None):
    if not academic_allowed(registry):
        raise DataSourceError(f'{what}: akademik ders deneyi izni kapali veya eksik '
                              '(policy.academic_course_experiment: enabled/approved_by/approved_at/scope/conditions).')
    return True
