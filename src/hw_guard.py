"""Hardware (thermal) safety for GPU-heavy production on the laptop (RTX 3050 Laptop 6 GB).

* GPU temperature / utilisation / power / VRAM are sampled every `interval_seconds` with nvidia-smi.
* Thresholds are conservative and never above the manufacturer limits that nvidia-smi reports
  (effective = min(configured, manufacturer - margin)); unknown manufacturer values stay unknown.
* Policy (pure state machine, testable):  ok -> warn (>= warn_c) -> paused (>= pause_c sustained) ->
  resumed only after cooling below resume_below_c for cooldown_min_seconds (hysteresis);
  emergency (>= emergency_c on N consecutive samples) latches and stops the run safely;
  a pause longer than max_pause_seconds also stops the run.
* The monitor runs in the autopilot process and publishes its state to outputs/automation/thermal_state.json;
  child steps (13 images, 24/25 clips) call wait_if_paused() before every scene generation.
* CPU temperature is reported only when a local sensor is actually readable; it is never invented and is not
  used for decisions (an ACPI thermal zone is not necessarily the CPU package temperature).
Nothing here installs software or changes system settings; it only reads sensors.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'config' / 'hardware_safety.json'
AUTO = ROOT / 'outputs' / 'automation'
STATE_FILE = AUTO / 'thermal_state.json'

DEFAULTS = {
    'enabled': True, 'interval_seconds': 5,
    'gpu': {'warn_c': 80, 'pause_c': 85, 'pause_sustain_seconds': 30, 'emergency_c': 90,
            'emergency_consecutive_samples': 2, 'resume_below_c': 75, 'cooldown_min_seconds': 120,
            'max_pause_seconds': 1800, 'manufacturer_margin_c': 5, 'start_max_c': 75,
            'busy_util_percent': 60, 'busy_samples': 3},
    'sensor_unavailable': {'block_start': True, 'pause_after_seconds': 60},
    'cpu': {'try_acpi_thermal_zone': True, 'use_for_decisions': False},
    'memory': {'start_min_mb': 4096, 'warn_below_mb': 1024,
               'critical_below_mb': 512, 'critical_samples': 2,
               'vram_warn_percent': 95},
    'timeline_max_samples': 4000,
}
QUERY = 'temperature.gpu,utilization.gpu,power.draw,power.limit,memory.used,memory.total'
FIELDS = ('gpu_temp_c', 'gpu_util_percent', 'power_w', 'power_limit_w', 'vram_used_mib', 'vram_total_mib')


class ThermalStop(RuntimeError):
    """Production must stop for hardware safety (emergency temperature, cooldown timeout, no sensor)."""


MEMORY_STOP_REASON = 'Kritik RAM yetersizligi'
_MEMORY_WORDS = ('ram ', 'ram;', 'ram:', ' ram', 'bellek', 'memory')


def is_memory_reason(reason) -> bool:
    """True when a stop/start problem text is about system RAM (not GPU temperature or sensors)."""
    text = f' {str(reason or "").lower()} '
    return any(w in text for w in _MEMORY_WORDS)


def stop_kind(reason) -> str:
    """'memory' for RAM safety stops, otherwise 'thermal' (temperature, cooldown, GPU sensor)."""
    return 'memory' if is_memory_reason(reason) else 'thermal'


def load_config(path=CONFIG) -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    if Path(path).is_file():
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        for key, value in data.items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    return cfg


def _float(text):
    text = str(text).strip()
    try:
        return float(text)
    except ValueError:
        return None  # "[N/A]", "N/A", "[Not Supported]" -> unknown, never guessed


def _run(cmd, timeout=10):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0)


def query_gpu(run=_run) -> dict | None:
    """One nvidia-smi sample of the first GPU, or None when it cannot be read."""
    try:
        out = run(['nvidia-smi', f'--query-gpu={QUERY}', '--format=csv,noheader,nounits'])
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(',')]
    if len(parts) < len(FIELDS):
        return None
    sample = dict(zip(FIELDS, (_float(p) for p in parts)))
    return sample if sample['gpu_temp_c'] is not None else None


def manufacturer_limits(run=_run) -> dict:
    """Shutdown / slowdown / max-operating temperatures as reported by the driver (None if N/A)."""
    keys = {'GPU Shutdown Temp': 'shutdown_c', 'GPU Slowdown Temp': 'slowdown_c',
            'GPU Max Operating Temp': 'max_operating_c', 'GPU Target Temperature': 'target_c'}
    limits = {v: None for v in keys.values()}
    try:
        out = run(['nvidia-smi', '-q', '-d', 'TEMPERATURE'])
    except (OSError, subprocess.SubprocessError):
        return limits
    if out.returncode != 0:
        return limits
    for line in out.stdout.splitlines():
        if ':' not in line:
            continue
        name, value = (s.strip() for s in line.split(':', 1))
        if name in keys and limits[keys[name]] is None:
            limits[keys[name]] = _float(value.replace('C', '').strip())
    return limits


def effective_thresholds(cfg: dict, limits: dict | None) -> dict:
    """Configured thresholds, lowered (never raised) below the manufacturer limits minus a margin."""
    g = cfg['gpu']
    margin = float(g.get('manufacturer_margin_c', 5))
    caps = [float(v) - margin for v in ((limits or {}).get('shutdown_c'), (limits or {}).get('slowdown_c'))
            if isinstance(v, (int, float))]
    emergency = min([float(g['emergency_c'])] + caps)
    max_op = (limits or {}).get('max_operating_c')
    pause = min(float(g['pause_c']), emergency - 2, *([float(max_op)] if isinstance(max_op, (int, float)) else []))
    warn = min(float(g['warn_c']), pause - 2)
    resume = min(float(g['resume_below_c']), warn - 2)
    return {'warn_c': warn, 'pause_c': pause, 'emergency_c': emergency, 'resume_below_c': resume,
            'start_max_c': min(float(g.get('start_max_c', resume)), resume),
            'pause_sustain_seconds': float(g['pause_sustain_seconds']),
            'emergency_consecutive_samples': int(g['emergency_consecutive_samples']),
            'cooldown_min_seconds': float(g['cooldown_min_seconds']),
            'max_pause_seconds': float(g['max_pause_seconds']),
            'source': {'configured': {k: g[k] for k in ('warn_c', 'pause_c', 'emergency_c', 'resume_below_c')},
                       'manufacturer': limits or {}, 'margin_c': margin}}


def ram_status() -> dict | None:
    try:
        if os.name == 'nt':
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                            ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                            ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                            ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                            ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return None
            return {'ram_total_mb': round(stat.ullTotalPhys / 2**20), 'ram_available_mb': round(stat.ullAvailPhys / 2**20)}
        info = {}
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, value = line.split(':', 1)
            info[key] = int(value.split()[0])
        return {'ram_total_mb': round(info['MemTotal'] / 1024), 'ram_available_mb': round(info['MemAvailable'] / 1024)}
    except Exception:
        return None


def cpu_temperature(cfg: dict, run=_run) -> dict:
    """Readable local sensor or an explicit 'okunamadi' (never an invented value)."""
    if os.name != 'nt' or not cfg.get('cpu', {}).get('try_acpi_thermal_zone', True):
        return {'value_c': None, 'status': 'okunamadi', 'reason': 'desteklenen yerel sensor yok'}
    cmd = ('(Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature -ErrorAction Stop | '
           'Select-Object -First 1).CurrentTemperature')
    try:
        out = run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', cmd], timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        return {'value_c': None, 'status': 'okunamadi', 'reason': type(exc).__name__}
    raw = _float(out.stdout) if out.returncode == 0 else None
    if raw is None or raw <= 0:
        return {'value_c': None, 'status': 'okunamadi', 'reason': 'WMI ACPI termal bolge okunamadi (yetki/destek yok)'}
    value = round(raw / 10 - 273.15, 1)
    if not 0 < value < 125:
        return {'value_c': None, 'status': 'okunamadi', 'reason': f'gecersiz sensor degeri ({raw})'}
    return {'value_c': value, 'status': 'okundu', 'source': 'ACPI termal bolge (CPU paket sicakligi olmayabilir)',
            'used_for_decisions': bool(cfg.get('cpu', {}).get('use_for_decisions', False))}


class ThermalPolicy:
    """Pure state machine. update(sample_or_None, now) -> state."""

    def __init__(self, thr: dict, sensor_cfg: dict | None = None):
        self.thr, self.sensor = thr, dict(DEFAULTS['sensor_unavailable'], **(sensor_cfg or {}))
        self.state, self.reason = 'ok', ''
        self.consecutive = 0
        self.above_pause_since = self.paused_since = self.below_since = self.lost_since = None
        self.events: list[dict] = []

    def _set(self, state, reason, now):
        if state != self.state:
            self.events.append({'at': now, 'from': self.state, 'to': state, 'reason': reason})
        self.state, self.reason = state, reason

    def update(self, sample: dict | None, now: float) -> str:
        if self.state in ('emergency', 'stop'):
            return self.state  # latched until the run ends
        t = self.thr
        temp = (sample or {}).get('gpu_temp_c')
        if temp is None:
            self.lost_since = self.lost_since if self.lost_since is not None else now
            if now - self.lost_since >= float(self.sensor['pause_after_seconds']) and self.state != 'paused':
                self.paused_since = now
                self.below_since = None
                self._set('paused', 'GPU sicakligi okunamiyor', now)
            if self.state == 'paused' and now - self.paused_since > t['max_pause_seconds']:
                self._set('stop', 'sensor uzun sure okunamadi', now)
            return self.state
        self.lost_since = None
        self.consecutive = self.consecutive + 1 if temp >= t['emergency_c'] else 0
        if self.consecutive >= t['emergency_consecutive_samples']:
            self._set('emergency', f'GPU {temp:.0f} C >= acil durdurma {t["emergency_c"]:.0f} C', now)
            return self.state
        if self.state == 'paused':
            if temp <= t['resume_below_c']:
                self.below_since = self.below_since if self.below_since is not None else now
                if now - self.below_since >= t['cooldown_min_seconds']:
                    self.paused_since = self.below_since = None
                    self.above_pause_since = None
                    self._set('ok', f'sogudu ({temp:.0f} C <= {t["resume_below_c"]:.0f} C)', now)
                    return self.state
            else:
                self.below_since = None
            if now - self.paused_since > t['max_pause_seconds']:
                self._set('stop', f'sogutma {t["max_pause_seconds"]:.0f} sn icinde tamamlanmadi', now)
            return self.state
        if temp >= t['pause_c']:
            self.above_pause_since = self.above_pause_since if self.above_pause_since is not None else now
            if now - self.above_pause_since >= t['pause_sustain_seconds']:
                self.paused_since, self.below_since = now, None
                self._set('paused', f'GPU {temp:.0f} C >= {t["pause_c"]:.0f} C ({t["pause_sustain_seconds"]:.0f} sn)', now)
                return self.state
        else:
            self.above_pause_since = None
        self._set('warn' if temp >= t['warn_c'] else 'ok',
                  f'GPU {temp:.0f} C >= uyari {t["warn_c"]:.0f} C' if temp >= t['warn_c'] else '', now)
        return self.state


def write_state(data: dict, path=STATE_FILE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def read_state(path=STATE_FILE) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


class MemoryPolicy:
    def __init__(self, cfg):
        self.cfg = dict(DEFAULTS['memory'], **(cfg or {}))
        self.consecutive = 0
        self.latched = False

    def update(self, ram, gpu):
        available = (ram or {}).get('ram_available_mb')
        warnings = []
        if isinstance(available, (int, float)):
            if available < self.cfg['warn_below_mb']:
                warnings.append(f'Bos RAM dusuk: {available} MB')
            if available < self.cfg['critical_below_mb']:
                self.consecutive += 1
            else:
                self.consecutive = 0
        else:
            self.consecutive = 0
            warnings.append('RAM sensoru okunamadi')

        used = (gpu or {}).get('vram_used_mib')
        total = (gpu or {}).get('vram_total_mib')
        if isinstance(used, (int, float)) and isinstance(total, (int, float)) and total > 0:
            percent = 100 * used / total
            if percent >= self.cfg['vram_warn_percent']:
                warnings.append(f'VRAM doluluk: %{percent:.1f}')

        if self.consecutive >= self.cfg['critical_samples']:
            self.latched = True

        return self.latched, warnings


class Monitor:
    """Background sampler (daemon thread). Publishes state for child processes; calls on_emergency once."""

    def __init__(self, cfg=None, query=query_gpu, limits=None, clock=time.time, state_path=STATE_FILE,
                 on_emergency=None):
        self.cfg = cfg or load_config()
        self.query, self.clock, self.state_path = query, clock, Path(state_path)
        self.limits = limits if limits is not None else manufacturer_limits()
        self.thr = effective_thresholds(self.cfg, self.limits)
        self.policy = ThermalPolicy(self.thr, self.cfg.get('sensor_unavailable'))
        self.memory_policy = MemoryPolicy(self.cfg.get('memory'))
        self.memory_warnings = []
        self.on_emergency, self._fired = on_emergency, False
        self.timeline: list[dict] = []
        self._stop = threading.Event()
        self._thread = None
        self.started = self.clock()

    def sample_once(self) -> str:
        now = self.clock()
        sample = self.query()
        ram = ram_status() or {}
        state = self.policy.update(sample, now)
        memory_stop, warnings = self.memory_policy.update(ram, sample)
        if warnings and warnings != self.memory_warnings:
            self.policy.events.append({
                'at': now, 'type': 'memory_warning',
                'warnings': warnings
            })
        self.memory_warnings = warnings
        if memory_stop and state not in ('emergency', 'stop'):
            self.policy._set('stop', MEMORY_STOP_REASON, now)
            state = self.policy.state
        row = {'t_seconds': round(now - self.started, 1), 'utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
               **{k: (sample or {}).get(k) for k in FIELDS}, **ram, 'state': state}
        self.timeline.append(row)
        limit = int(self.cfg.get('timeline_max_samples', 4000))
        if len(self.timeline) > limit:
            self.timeline = self.timeline[::2]  # keep the whole run at half resolution
        write_state({'state': state, 'reason': self.policy.reason, 'updated_epoch': time.time(), 'pid': os.getpid(),
                     'ram_available_mb': ram.get('ram_available_mb'),
                     'memory_warnings': warnings,
                     'gpu_temp_c': (sample or {}).get('gpu_temp_c'), 'thresholds': {k: v for k, v in self.thr.items()
                                                                                    if k != 'source'}},
                    self.state_path)
        if state in ('emergency', 'stop') and not self._fired:
            self._fired = True
            if self.on_emergency:
                try:
                    self.on_emergency(state, self.policy.reason)
                except Exception:
                    pass
        return state

    def _loop(self):
        interval = float(self.cfg.get('interval_seconds', 5))
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception:
                pass
            self._stop.wait(interval)

    def start(self):
        self._thread = threading.Thread(target=self._loop, name='hw_guard', daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=15)
        write_state({'state': 'inactive', 'updated_epoch': time.time(), 'pid': os.getpid()}, self.state_path)

    @property
    def state(self):
        return self.policy.state

    def wait_until_safe(self, sleep=time.sleep, log=print):
        """Between steps: block while paused; raise ThermalStop on emergency / cooldown timeout."""
        announced = False
        while True:
            state = self.policy.state
            if state in ('emergency', 'stop'):
                raise ThermalStop(self.policy.reason)
            if state != 'paused':
                return
            if not announced:
                log(f'Termal bekleme: {self.policy.reason}; yeni GPU isi baslatilmiyor.')
                announced = True
            sleep(float(self.cfg.get('interval_seconds', 5)))

    def summary(self) -> dict:
        def col(name):
            return [r[name] for r in self.timeline if isinstance(r.get(name), (int, float))]
        out = {'samples': len(self.timeline), 'interval_seconds': self.cfg.get('interval_seconds'),
               'thresholds': self.thr, 'final_state': self.policy.state, 'events': self.policy.events}
        for name, key in (('gpu_temp_c', 'gpu_temp_c'), ('gpu_util_percent', 'gpu_util_percent'), ('power_w', 'power_w'),
                          ('vram_used_mib', 'vram_used_mib')):
            values = col(key)
            out[name] = ({'max': max(values), 'mean': round(sum(values) / len(values), 1)} if values else 'okunamadi')
        ram = col('ram_available_mb')
        out['ram_available_mb_min'] = min(ram) if ram else 'okunamadi'
        totals = col('vram_total_mib')
        out['vram_total_mib'] = totals[0] if totals else 'okunamadi'
        return out

    def write_timeline(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cols = ['t_seconds', 'utc', *FIELDS, 'ram_total_mb', 'ram_available_mb', 'state']
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=cols, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(self.timeline)
        return path


def wait_if_paused(state_path=STATE_FILE, sleep=time.sleep, clock=time.time, max_age=30.0, log=print,
                   max_wait=None) -> None:
    """Called by child steps before each GPU generation. No monitor (stale/absent state) -> no effect."""
    announced, started = False, clock()
    while True:
        data = read_state(state_path)
        if not data or data.get('state') in (None, 'inactive') or clock() - float(data.get('updated_epoch', 0)) > max_age:
            return
        state = data['state']
        if state in ('emergency', 'stop'):
            raise ThermalStop(f"Donanim guvenligi: {data.get('reason')}")
        if state != 'paused':
            return
        if not announced:
            log(f"Termal bekleme ({data.get('reason')}); sahne uretimi sogumayi bekliyor.")
            announced = True
        limit = max_wait if max_wait is not None else float(load_config()['gpu']['max_pause_seconds']) + 60
        if clock() - started > limit:
            raise ThermalStop('Termal bekleme suresi asildi.')
        sleep(5)


def check_start(cfg=None, query=query_gpu, limits=None, sleep=time.sleep, ram_query=ram_status) -> dict:
    """Before production: sensor readable, GPU cool enough, GPU not busy with someone else's work."""
    cfg = cfg or load_config()
    thr = effective_thresholds(cfg, limits if limits is not None else manufacturer_limits())
    samples = []
    for i in range(max(1, int(cfg['gpu'].get('busy_samples', 3)))):
        samples.append(query())
        if i + 1 < int(cfg['gpu'].get('busy_samples', 3)):
            sleep(float(cfg.get('interval_seconds', 5)))
    readable = [s for s in samples if s]
    problems = []
    if not readable:
        if cfg['sensor_unavailable'].get('block_start', True):
            problems.append('GPU sensoru (nvidia-smi) okunamadi; sicaklik izlenemeden GPU uretimi baslatilmaz')
    else:
        temp = max(s['gpu_temp_c'] for s in readable)
        if temp > thr['start_max_c']:
            problems.append(f"GPU sicakligi {temp:.0f} C > baslatma siniri {thr['start_max_c']:.0f} C (once sogumali)")
        utils = [s.get('gpu_util_percent') for s in readable if s.get('gpu_util_percent') is not None]
        if utils and len(utils) == len(samples) and min(utils) >= float(cfg['gpu'].get('busy_util_percent', 60)):
            problems.append(f'GPU baska bir is tarafindan mesgul (kullanim >= %{min(utils):.0f}, {len(utils)} ornek)')
    memory = dict(DEFAULTS['memory'], **cfg.get('memory', {}))
    ram = ram_query() or {}
    available = ram.get('ram_available_mb')
    if not isinstance(available, (int, float)):
        problems.append('RAM sensoru okunamadi; uretim baslatilmaz')
    elif available < memory['start_min_mb']:
        problems.append(f"Bos RAM {available} MB < baslatma siniri {memory['start_min_mb']} MB")
    return {'ok': not problems, 'problems': problems, 'samples': samples,
            'thresholds': thr, 'memory': memory, 'ram': ram}
