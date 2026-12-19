"""Authorization, limits and locking for unattended PRIVATE production/upload (no network, no GPU here).

Everything that can stop an unattended run is decided here so it is testable without YouTube or ComfyUI:
  * authorization window + revocation + emergency STOP file,
  * per-day limit in TSI (fixed +03:00) counted from the upload index (idempotent re-runs),
  * scheduled-slot rule (a missed slot is never made up -> no batch uploads after the PC was off),
  * single-run lock across processes (stale lock of a dead process is moved aside, never deleted),
  * topic exclusion (configured + topics/titles already on the channel + topics produced in this run).
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / 'outputs' / 'automation'
STATE = AUTO / 'autonomy_state.json'
STOP = AUTO / 'STOP'
LOCK = AUTO / 'autopilot.lock'
TSI = timezone(timedelta(hours=3))
MODE = 'autonomous_private'


class AutopilotStop(RuntimeError):
    """Expected, safe stop (not authorized, limit reached, STOP file, outside slot...)."""

    def __init__(self, message, code='stopped'):
        super().__init__(message)
        self.code = code


def parse_time(value):
    if not value:
        return None
    dt = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def tsi_day(dt):
    return dt.astimezone(TSI).date().isoformat()


def read_state(path=None):
    path = path or STATE
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def write_state(state, path=None):
    path = path or STATE
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(path).with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def authorization(policy, now, state=None, stop_path=None):
    """Raise AutopilotStop unless unattended private upload is authorized right now."""
    auto = policy.get('autonomous_private_upload') or {}
    state = read_state() if state is None else state
    stop_path = stop_path or STOP
    if Path(stop_path).exists():
        raise AutopilotStop(f'Acil durdurma dosyasi var ({Path(stop_path).name}); `autonomy-resume` ile kaldirilir.', 'stop_file')
    if state.get('revoked'):
        raise AutopilotStop('Otomatik yukleme yetkisi geri alinmis (' + str(state.get('revoked_at')) + ').', 'revoked')
    if not auto.get('enabled'):
        raise AutopilotStop('Otomatik yukleme politikada kapali.', 'disabled')
    if auto.get('privacy') != 'private':
        raise AutopilotStop('Politika private disi gizlilik iceriyor; yalniz private izinli.', 'bad_policy')
    if not str(auto.get('expected_channel_id', '')).startswith('UC'):
        raise AutopilotStop('expected_channel_id eksik.', 'bad_policy')
    start, end = parse_time(auto.get('window_start')), parse_time(auto.get('window_end'))
    if not start or not end:
        raise AutopilotStop('Yetki penceresi tanimsiz.', 'bad_policy')
    if now < start:
        raise AutopilotStop('Yetki penceresi henuz baslamadi.', 'outside_window')
    if now > end:
        raise AutopilotStop('Yetki penceresi bitti (' + auto['window_end'] + '); yeni otomatik yukleme yok.', 'outside_window')
    return auto


def day_limit(auto, day, state=None):
    state = read_state() if state is None else state
    limits = auto.get('daily_limits') or {}
    hard = int((limits.get('hard_max_by_date_tsi') or {}).get(day, limits.get('hard_max_per_day', 3)))
    value = (state.get('day_limits') or {}).get(day, (limits.get('by_date_tsi') or {}).get(day, limits.get('default', 0)))
    return max(0, min(int(value), hard))


def uploads_on_day(index, day):
    return [r for r in index.values() if r.get('mode') == MODE and r.get('uploaded_at')
            and tsi_day(parse_time(r['uploaded_at'])) == day]


def remaining_today(policy, index, now, state=None):
    auto = policy.get('autonomous_private_upload') or {}
    day = tsi_day(now)
    limit = day_limit(auto, day, state)
    done = len(uploads_on_day(index, day))
    return max(0, limit - done), limit, done


def schedule_cfg(policy, state=None):
    state = read_state() if state is None else state
    cfg = dict(policy.get('schedule') or {})
    cfg.update(state.get('schedule') or {})
    return cfg


def due_slot(policy, now, state=None):
    """Slot id ('YYYY-MM-DDTHH:MM') when a scheduled run may produce now, else AutopilotStop.
    Only the grace period right after a configured hour counts; a missed slot is NOT made up."""
    state = read_state() if state is None else state
    cfg = schedule_cfg(policy, state)
    if not cfg.get('enabled'):
        raise AutopilotStop('Zamanlanmis uretim kapali (schedule.enabled=false).', 'schedule_disabled')
    local = now.astimezone(TSI)
    grace = timedelta(minutes=int(cfg.get('slot_grace_minutes', 45)))
    for hhmm in cfg.get('hours_tsi') or []:
        if not re.fullmatch(r'\d{2}:\d{2}', hhmm):
            continue
        h, m = map(int, hhmm.split(':'))
        slot = local.replace(hour=h, minute=m, second=0, microsecond=0)
        if slot <= local <= slot + grace:
            slot_id = slot.strftime('%Y-%m-%dT%H:%M')
            if slot_id in (state.get('slots_done') or []):
                raise AutopilotStop(f'{slot_id} slotu zaten calisti.', 'slot_done')
            return slot_id
    raise AutopilotStop('Su an planli bir uretim slotu degil.', 'not_slot_time')


HW_RETRY_DEFAULTS = {'max_per_slot': 2, 'cooldown_minutes': 20}


def hw_retry_cfg(policy, state=None):
    """schedule.hardware_retry overrides (max_per_slot, cooldown_minutes); 0 retries disables it."""
    return dict(HW_RETRY_DEFAULTS, **(schedule_cfg(policy, state).get('hardware_retry') or {}))


def release_slot_for_retry(slot_id, now, reason, cfg=None, path=None):
    """Un-mark a slot stopped by a hardware safety stop so a later wake of the SAME TSI day may retry it,
    not before now + cooldown and at most cfg['max_per_slot'] times. Returns what was done."""
    cfg = dict(HW_RETRY_DEFAULTS, **(cfg or {}))
    state = read_state(path)
    retries = dict(state.get('slot_retries') or {})
    rec = dict(retries.get(slot_id) or {'count': 0})
    limit = int(cfg['max_per_slot'])
    if slot_id[:10] != tsi_day(now):
        return {'released': False, 'why': 'slot bugune (TSI) ait degil'}
    if rec['count'] >= limit:
        return {'released': False, 'why': f"yeniden deneme hakki bitti ({rec['count']}/{limit})"}
    not_before = now + timedelta(minutes=float(cfg['cooldown_minutes']))
    rec.update(count=rec['count'] + 1, last_at=now.isoformat(), reason=str(reason)[:200],
               not_before=not_before.isoformat())
    retries[slot_id] = rec
    state['slot_retries'] = dict(list(retries.items())[-50:])
    state['slots_done'] = [s for s in (state.get('slots_done') or []) if s != slot_id]
    write_state(state, path)
    return {'released': True, 'attempt': rec['count'], 'max': limit, 'not_before': rec['not_before']}


def retry_wait(slot_id, now, state):
    """True while a released slot is still in its cooldown."""
    nb = ((state.get('slot_retries') or {}).get(slot_id) or {}).get('not_before')
    try:
        return bool(nb) and now < datetime.fromisoformat(nb)
    except ValueError:
        return False


def mark_slot(slot_id, path=None):
    state = read_state(path)
    done = list(state.get('slots_done') or [])
    if slot_id not in done:
        done.append(slot_id)
    state['slots_done'] = done[-200:]
    write_state(state, path)


def due_slots(policy, now, state=None):
    """TODAY's (TSI) configured slots whose time has come and that have not run yet, oldest first.
    A slot missed earlier the same day (PC off / late start) is made up; previous days are never accumulated."""
    state = read_state() if state is None else state
    cfg = schedule_cfg(policy, state)
    if not cfg.get('enabled'):
        raise AutopilotStop('Zamanlanmis uretim kapali (schedule.enabled=false).', 'schedule_disabled')
    local = now.astimezone(TSI)
    done = set(state.get('slots_done') or [])
    out = []
    for hhmm in sorted(cfg.get('hours_tsi') or []):
        if not re.fullmatch(r'\d{2}:\d{2}', hhmm):
            continue
        h, m = map(int, hhmm.split(':'))
        slot = local.replace(hour=h, minute=m, second=0, microsecond=0)
        slot_id = slot.strftime('%Y-%m-%dT%H:%M')
        if slot <= local and slot_id not in done and not retry_wait(slot_id, now, state):
            out.append(slot_id)
    return out


QUEUE_DEFAULTS = {'offline_retry_minutes': 20, 'api_backoff_minutes': [20, 40, 80, 160, 240],
                  'max_api_error_attempts': 6, 'max_catchup_per_run': 3,
                  'connectivity_host': 'youtube.googleapis.com', 'connectivity_timeout_seconds': 5}


def queue_cfg(policy):
    return dict(QUEUE_DEFAULTS, **(policy.get('upload_queue') or {}))


def online(host='youtube.googleapis.com', port=443, timeout=5.0):
    """Cheap reachability check (DNS + TCP connect). No API call, no quota, no GPU."""
    import socket
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


NETWORK_PATTERN = re.compile(
    r'(timed? ?out|connection (refused|reset|aborted|error)|getaddrinfo|name resolution|nameresolution|'
    r'servernotfound|unable to find the server|temporary failure|network is unreachable|no route to host|'
    r'transporterror|remotedisconnected|connectionerror|winerror 100(5[34]|60|61|65)|winerror 11001|'
    r'sslerror|eof occurred|max retries exceeded|internet)', re.I)


def is_network_error(exc):
    text = f'{type(exc).__name__}: {exc}'
    return isinstance(exc, (ConnectionError, TimeoutError)) or bool(NETWORK_PATTERN.search(text))


def net_check_due(state, now, cfg, force=False):
    """Offline: re-check only every offline_retry_minutes (forced at start-up / slot time / manual runs)."""
    if force:
        return True
    nxt = parse_time((state.get('net') or {}).get('next_check_at'))
    return nxt is None or now >= nxt


def record_net(online_now, now, cfg, path=None):
    state = read_state(path)
    net = {'last_check_at': now.isoformat(), 'online': bool(online_now)}
    if not online_now:
        net['next_check_at'] = (now + timedelta(minutes=float(cfg['offline_retry_minutes']))).isoformat()
        net['offline_since'] = (state.get('net') or {}).get('offline_since') or now.isoformat()
    state['net'] = net
    write_state(state, path)
    return net


def retry_after(job, now, cfg, network):
    """Next upload attempt time: fixed interval while offline, growing backoff for API errors."""
    if network:
        minutes = float(cfg['offline_retry_minutes'])
    else:
        steps = list(cfg['api_backoff_minutes']) or [20]
        minutes = float(steps[min(max(int(job.get('upload_api_errors', 1)) - 1, 0), len(steps) - 1)])
    return (now + timedelta(minutes=minutes)).isoformat()


HEAVY_MAX_HOURS = 6


def heavy_busy(path=None):
    """Offline heavy work (model training / quality experiment) holding outputs/automation/heavy_work.lock with a
    live pid -> its info dict, else None. Production is not started on top of it (shared CPU/GPU/RAM)."""
    path = Path(path) if path else LOCK.with_name('heavy_work.lock')
    if not path.exists():
        return None
    try:
        info = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    started = parse_time(info.get('started_at'))
    if started is None or datetime.now(timezone.utc) - started > timedelta(hours=HEAVY_MAX_HOURS):
        return None  # a lock older than any real training/experiment never blocks production (pid reuse safety)
    return info if info.get('pid') and pid_alive(info['pid']) else None


# ------------------------------------------------------------------ lock
def pid_alive(pid):
    pid = int(pid)
    if pid <= 0:
        return False
    if os.name == 'nt':
        import ctypes
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        try:
            kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        finally:
            kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)  # POSIX: signal 0 only checks existence
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class RunLock:
    """Exclusive cross-process lock file. A lock left by a dead process is renamed aside (kept as evidence)."""

    def __init__(self, path=None, alive=pid_alive):
        path = path or LOCK
        self.path, self.alive, self.held = Path(path), alive, False

    def acquire(self, info=None):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            except FileExistsError:
                try:
                    old = json.loads(self.path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    old = {}
                if old.get('pid') and self.alive(old['pid']):
                    raise AutopilotStop(f"Baska bir uretim calisiyor (pid {old['pid']}, {old.get('started_at')}).",
                                        'already_running') from None
                stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                self.path.rename(self.path.with_name(f'autopilot_lock_stale_{stamp}.json'))
                continue
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump({'pid': os.getpid(), 'started_at': datetime.now(timezone.utc).isoformat(), **(info or {})}, stream)
            self.held = True
            return self
        raise AutopilotStop('Kilit alinamadi.', 'already_running')

    def release(self):
        if self.held and self.path.exists():
            self.path.unlink()  # only our own lock file
        self.held = False

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()


# ------------------------------------------------------------------ topics
def excluded_topics(policy, index, titles_by_topic, channel_titles=(), extra=()):
    auto = policy.get('autonomous_private_upload') or {}
    out = set(auto.get('excluded_topics') or []) | set(extra)
    out |= {r.get('topic') for r in index.values() if r.get('topic')}
    words = [w.lower() for w in auto.get('excluded_title_keywords') or []]
    channel = [t.lower() for t in channel_titles if t]
    for topic, title in titles_by_topic.items():
        low = (title or '').lower()
        if any(w in low for w in words) or low in channel:
            out.add(topic)
    return sorted(t for t in out if t)


def new_job_id(now, topic):
    slug = re.sub(r'[^a-z0-9]+', '-', (topic or 'auto').lower()).strip('-')[:24]
    return now.astimezone(TSI).strftime('%Y%m%d-%H%M%S') + '-' + slug
