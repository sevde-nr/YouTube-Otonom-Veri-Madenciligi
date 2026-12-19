"""ComfyUI process management for unattended production (no install, no download).

ensure_ready():
  1. If the local server answers, the running ComfyUI is reused (owned=False, never closed by us).
  2. If a ComfyUI process exists but does not answer yet, we wait for it instead of starting a second one.
  3. Otherwise ComfyUI is started from the EXISTING installation (config/comfyui_runtime.json, or paths detected
     there) and we wait until the server answers AND every node class / model file named in the production
     workflows is listed by /object_info. Timeout -> ComfyUIError (caller stops safely, nothing is uploaded).
shutdown():
  Only a process this module started (pid + process start time recorded), only when /queue is empty.
Only http(s)://127.0.0.1 / localhost servers are accepted.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from security_utils import require_local_url  # noqa: E402

CONFIG = ROOT / 'config' / 'comfyui_runtime.json'
AUTO = ROOT / 'outputs' / 'automation'
STATE = AUTO / 'comfyui_owned.json'
LOG_DIR = ROOT / 'outputs' / 'automation' / 'logs'
MODEL_INPUTS = ('ckpt_name', 'unet_name', 'clip_name', 'clip_name1', 'clip_name2', 'vae_name')
CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW = 0x00000200, 0x08000000


class ComfyUIError(RuntimeError):
    pass


def load_config(path=CONFIG):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _now():
    return datetime.now(timezone.utc).isoformat()


def http_json(url, timeout=5.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # local URL only (validated by callers)
        return json.loads(resp.read().decode('utf-8'))


def server_alive(server, get=http_json):
    try:
        get(server.rstrip('/') + '/system_stats', 5.0)
        return True
    except (urllib.error.URLError, OSError, ValueError):
        return False


def required_from_workflows(paths, root=ROOT):
    """(node classes, {(class_type, input_name): value}) needed by the production workflows."""
    classes, models = set(), {}
    for rel in paths:
        wf = json.loads((root / rel).read_text(encoding='utf-8'))
        for node in wf.values():
            if not isinstance(node, dict) or 'class_type' not in node:
                continue
            classes.add(node['class_type'])
            for key in MODEL_INPUTS:
                value = (node.get('inputs') or {}).get(key)
                if isinstance(value, str):
                    models[(node['class_type'], key)] = value
    return classes, models


def _options(spec):
    """Combo options from an /object_info input spec (old list format or new COMBO format)."""
    if not spec:
        return None
    first = spec[0]
    if isinstance(first, list):
        return first
    if first == 'COMBO' and len(spec) > 1 and isinstance(spec[1], dict):
        return spec[1].get('options')
    return None


def missing_requirements(object_info, classes, models):
    missing = sorted(f'node:{c}' for c in classes if c not in object_info)
    for (cls, key), value in sorted(models.items()):
        info = object_info.get(cls)
        if not info:
            continue
        inputs = {**(info.get('input', {}).get('required') or {}), **(info.get('input', {}).get('optional') or {})}
        options = _options(inputs.get(key))
        if options is not None and value not in options:
            missing.append(f'model:{cls}.{key}={value}')
    return missing


def models_ready(server, cfg, get=http_json, root=ROOT):
    classes, models = required_from_workflows(cfg.get('required_workflows', []), root)
    try:
        info = get(server.rstrip('/') + '/object_info', 30.0)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return False, [f'object_info okunamadi: {type(exc).__name__}']
    missing = missing_requirements(info, classes, models)
    return not missing, missing


def queue_empty(server, get=http_json):
    try:
        q = get(server.rstrip('/') + '/queue', 5.0)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return not q.get('queue_running') and not q.get('queue_pending')


# ------------------------------------------------------------------ Windows process helpers
def _powershell(cmd, timeout=30):
    out = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', cmd],
                         capture_output=True, text=True, timeout=timeout)
    return out.stdout.strip()


def comfy_processes():
    """Running ComfyUI processes (pid + short kind); command lines are not logged."""
    if os.name != 'nt':
        return []
    cmd = ("Get-CimInstance Win32_Process | Where-Object { ($_.Name -eq 'ComfyUI.exe') -or "
           "($_.CommandLine -match 'ComfyUI' -and $_.CommandLine -match 'main\\.py') } | "
           "Select-Object ProcessId,Name | ConvertTo-Json -Compress")
    try:
        raw = _powershell(cmd)
    except (OSError, subprocess.SubprocessError):
        return []
    if not raw:
        return []
    data = json.loads(raw)
    rows = data if isinstance(data, list) else [data]
    return [{'pid': int(r['ProcessId']), 'name': r.get('Name')} for r in rows]


def process_start_time(pid):
    if os.name != 'nt':
        try:
            return str(os.stat(f'/proc/{pid}').st_mtime)
        except OSError:
            return None
    try:
        out = _powershell(f"(Get-Process -Id {int(pid)} -ErrorAction Stop).StartTime.ToUniversalTime().ToString('o')")
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


def kill_tree(pid):
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(int(pid)), '/T', '/F'], capture_output=True, timeout=60)
    else:
        try:
            os.kill(int(pid), 15)
        except OSError:
            pass


# ------------------------------------------------------------------ launch
def _first(paths):
    for p in paths:
        if p and Path(p).is_file():
            return Path(p)
    return None


def detect(cfg, env=os.environ):
    """Launch candidates inside the EXISTING installation (configured paths win). Nothing is installed."""
    inst = Path(cfg['install_dir']) if cfg.get('install_dir') else None
    appdata, local = env.get('APPDATA', ''), env.get('LOCALAPPDATA', '')
    python = _first([cfg.get('python')] + ([inst / '.venv/Scripts/python.exe', inst.parent / '.venv/Scripts/python.exe',
                                            inst / 'venv/Scripts/python.exe',
                                            inst.parent / 'python_embeded/python.exe'] if inst else []))
    main_py = _first([cfg.get('main_py')] + ([inst / 'main.py'] if inst else []))
    extra = _first([cfg.get('extra_model_paths_config')] + ([inst / 'extra_model_paths.yaml'] if inst else []) +
                   ([Path(appdata) / 'ComfyUI' / 'extra_models_config.yaml'] if appdata else []))
    desktop = _first([cfg.get('desktop_exe')] + ([Path(local) / 'Programs' / '@comfyorgcomfyui-electron' / 'ComfyUI.exe',
                                                  Path(local) / 'Programs' / 'ComfyUI' / 'ComfyUI.exe'] if local else []))
    mode = cfg.get('launch_mode', 'auto')
    if mode == 'auto':
        mode = 'python_main' if python and main_py else ('desktop_app' if desktop else 'none')
    return {'mode': mode, 'python': python, 'main_py': main_py, 'extra_model_paths_config': extra,
            'desktop_exe': desktop}


def launch_command(found, server):
    port = server.rstrip('/').rsplit(':', 1)[-1]
    if found['mode'] == 'python_main':
        if not (found['python'] and found['main_py']):
            raise ComfyUIError('python_main secildi ama python/main.py bulunamadi (config/comfyui_runtime.json).')
        cmd = [str(found['python']), str(found['main_py']), '--listen', '127.0.0.1', '--port', port]
        extra = found.get('extra_model_paths_config')
        # main.py auto-loads extra_model_paths.yaml next to itself; pass any other file explicitly.
        if extra and Path(extra).parent != Path(found['main_py']).parent:
            cmd += ['--extra-model-paths-config', str(extra)]
        return cmd, Path(found['main_py']).parent
    if found['mode'] == 'desktop_app':
        if not found['desktop_exe']:
            raise ComfyUIError('desktop_app secildi ama ComfyUI.exe bulunamadi.')
        return [str(found['desktop_exe'])], Path(found['desktop_exe']).parent
    raise ComfyUIError('ComfyUI baslatma yolu bulunamadi; config/comfyui_runtime.json icinde python/main_py '
                       'veya desktop_exe belirtin (`python auto_shorts.py comfyui-check`).')


def read_state(path=STATE):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def write_state(data, path=STATE):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def owned_alive(state, start_time=process_start_time):
    return bool(state.get('pid') and not state.get('closed_at')
                and state.get('process_start_time') and start_time(state['pid']) == state['process_start_time'])


def wait_ready(server, cfg, deadline, get=http_json, sleep=time.sleep, clock=time.time, root=ROOT, proc=None):
    """Server answers AND every node/model of the production workflows is listed by /object_info.
    Models that stay missing while the server answers are a path/config problem, not slowness: fail fast."""
    last = ['sunucu yanit vermiyor']
    grace = float(cfg.get('models_grace_seconds', 90))
    missing_since = None
    while clock() < deadline:
        if proc is not None and proc.poll() is not None:
            raise ComfyUIError(f'Baslatilan ComfyUI sureci erken kapandi (kod {proc.returncode}); log: {LOG_DIR}')
        if server_alive(server, get):
            ok, missing = models_ready(server, cfg, get, root)
            if ok:
                return True
            last = missing
            if any(m.startswith(('model:', 'node:')) for m in missing):
                missing_since = missing_since if missing_since is not None else clock()
                if clock() - missing_since >= grace:
                    raise ComfyUIError('ComfyUI calisiyor ama is akisinin model/dugumleri gorunmuyor (model yolu '
                                       'yapilandirmasi?): ' + '; '.join(missing[:6]))
        sleep(float(cfg.get('poll_seconds', 5)))
    raise ComfyUIError('ComfyUI zaman asiminda hazir olmadi: ' + '; '.join(last[:6]))


MODEL_FOLDERS = ('checkpoints', 'clip', 'text_encoders', 'clip_vision', 'unet', 'diffusion_models', 'vae', 'loras',
                 'upscale_models', 'embeddings', 'controlnet', 'latent_upscale_models')


def write_extra_paths(models_root, path=None):
    """Project-local extra_model_paths file for the EXISTING shared model folder (nothing is copied/downloaded)."""
    path = Path(path or AUTO / 'comfyui_extra_model_paths.yaml')
    path.parent.mkdir(parents=True, exist_ok=True)
    base = str(models_root).replace('\\', '/')
    lines = ['# Otomatik uretildi (auto_shorts): mevcut paylasilan model klasoru. Elle degistirmeyin.',
             'autoshorts_shared_models:', f'    base_path: "{base}"']
    lines += [f'    {name}: {name}' for name in MODEL_FOLDERS]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def resolve_extra_paths(found, cfg):
    """Existing extra_model_paths file wins; otherwise one is generated for config `models_root` (if it exists)."""
    if found.get('extra_model_paths_config') or found.get('mode') != 'python_main':
        return found
    root = cfg.get('models_root')
    if root and Path(root).is_dir():
        found = dict(found, extra_model_paths_config=write_extra_paths(root), extra_model_paths_generated=True)
    return found


def ensure_ready(cfg=None, get=http_json, processes=comfy_processes, popen=subprocess.Popen,
                 sleep=time.sleep, clock=time.time, start_time=process_start_time, root=ROOT, state_path=STATE):
    """Returns a dict describing what was done: {'server','owned','action','pid'}."""
    cfg = cfg or load_config()
    server = require_local_url(cfg.get('server', 'http://127.0.0.1:8188'), 'ComfyUI')
    timeout = float(cfg.get('ready_timeout_seconds', 420))
    if server_alive(server, get):
        state = read_state(state_path)
        owned = owned_alive(state, start_time)
        wait_ready(server, cfg, clock() + timeout, get, sleep, clock, root)
        return {'server': server, 'owned': owned, 'action': 'reused_owned' if owned else 'reused_existing',
                'pid': state.get('pid') if owned else None, 'models_verified': True}
    running = processes()
    if running:
        # A ComfyUI is starting (or hung): never start a second one; wait for it.
        wait_ready(server, cfg, clock() + timeout, get, sleep, clock, root)
        return {'server': server, 'owned': False, 'action': 'waited_existing_process', 'pid': None,
                'models_verified': True}
    if cfg.get('launch_mode') == 'never':
        raise ComfyUIError('ComfyUI calismiyor ve otomatik baslatma kapali (launch_mode=never).')
    found = resolve_extra_paths(detect(cfg), cfg)
    cmd, cwd = launch_command(found, server)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / ('comfyui_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.log')
    flags = (CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW) if os.name == 'nt' else 0
    with open(log_path, 'ab') as log:
        proc = popen(cmd, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                     creationflags=flags)
    state = {'pid': proc.pid, 'mode': found['mode'], 'started_at': _now(), 'server': server,
             'extra_model_paths_config': str(found.get('extra_model_paths_config') or ''),
             'extra_model_paths_generated': bool(found.get('extra_model_paths_generated')),
             'process_start_time': start_time(proc.pid), 'log': str(log_path), 'closed_at': None}
    write_state(state, state_path)
    try:
        wait_ready(server, cfg, clock() + timeout, get, sleep, clock, root, proc=proc)
    except ComfyUIError:
        # Our own half-started process is stopped so that no orphan keeps the GPU.
        kill_tree(proc.pid)
        state.update(closed_at=_now(), close_reason='not_ready_timeout')
        write_state(state, state_path)
        raise
    return {'server': server, 'owned': True, 'action': 'started', 'pid': proc.pid, 'models_verified': True,
            'extra_model_paths_config': state['extra_model_paths_config'] or None,
            'extra_model_paths_generated': state['extra_model_paths_generated']}


def shutdown(info, cfg=None, get=http_json, kill=kill_tree, start_time=process_start_time, state_path=STATE,
             sleep=time.sleep, cleanup_failed=False, post=None):
    """Close ComfyUI only if WE started it, it is still the same process, and its queue is empty."""
    cfg = cfg or load_config()
    if not info or not info.get('owned'):
        return 'not_owned_left_running'
    if not cfg.get('close_after_run', True):
        return 'close_disabled'
    state = read_state(state_path)
    if not owned_alive(state, start_time) or state.get('pid') != info.get('pid'):
        return 'owned_process_gone_or_changed'
    if queue_empty(info['server'], get) is not True:
        if not cleanup_failed:
            return 'queue_busy_left_running'
        try:
            server = info['server'].rstrip('/')
            q = get(server + '/queue', 5.0)
            running = q['queue_running']
            pending = q['queue_pending']
            if not isinstance(running, list) or not isinstance(pending, list):
                return 'queue_unverified_left_running'
            if any(not _ours(item) for item in running + pending):
                return 'foreign_queue_left_running'
            send = post or post_json
            if pending:
                send(server + '/queue', {'delete': [item[1] for item in pending]})
            if running:
                send(server + '/interrupt', {})
            for _ in range(10):
                if queue_empty(server, get) is True:
                    break
                sleep(1)
            else:
                return 'queue_cleanup_unverified_left_running'
        except Exception:
            return 'queue_cleanup_failed_left_running'
    if not owned_alive(state, start_time):
        return 'owned_process_gone_or_changed'
    if queue_empty(info['server'], get) is not True:
        return 'queue_busy_left_running'
    kill(state['pid'])
    for _ in range(10):
        sleep(1)
        if not owned_alive(state, start_time) and not server_alive(info['server'], get):
            state.update(closed_at=_now(), close_reason='production_finished')
            write_state(state, state_path)
            return 'closed'
    return 'shutdown_unverified_left_running'


def check(cfg=None, get=http_json):
    """Dry run for the user: what would happen, which paths were detected. Starts nothing."""
    cfg = cfg or load_config()
    server = require_local_url(cfg.get('server', 'http://127.0.0.1:8188'), 'ComfyUI')
    found = detect(cfg)
    alive = server_alive(server, get)
    if not found['extra_model_paths_config'] and cfg.get('models_root'):
        print('extra_model_paths bulunamadi; baslatilirsa proje icinde uretilecek:',
              AUTO / 'comfyui_extra_model_paths.yaml', '->', cfg['models_root'],
              '(klasor VAR)' if Path(cfg['models_root']).is_dir() else '(klasor YOK)')
    print('Sunucu:', server, '| yanit:', 'EVET' if alive else 'HAYIR')
    print('Calisan ComfyUI sureci:', len(comfy_processes()))
    print('Baslatma modu:', found['mode'])
    for k in ('python', 'main_py', 'extra_model_paths_config', 'desktop_exe'):
        print(f'  {k}:', found[k] or 'bulunamadi')
    if alive:
        ok, missing = models_ready(server, cfg, get)
        print('Is akisi dugumleri/modelleri:', 'HAZIR' if ok else 'EKSIK ' + '; '.join(missing))
    else:
        try:
            print('Baslatma komutu:', ' '.join(launch_command(found, server)[0]))
        except ComfyUIError as exc:
            print('UYARI:', exc)
    return found


OUR_PREFIXES = ('AutoShorts_', 'autoshorts/', 'quality_lab/', 'qlab_')


def _ours(item):
    """Queue item submitted by this project (its save-node filename prefix); other users' jobs are left alone."""
    try:
        prompt = item[2]
    except (IndexError, TypeError):
        return False
    for node in (prompt or {}).values():
        prefix = str(((node or {}).get('inputs') or {}).get('filename_prefix', ''))
        if prefix.startswith(OUR_PREFIXES):
            return True
    return False


def post_json(url, data, timeout=10.0):
    req = urllib.request.Request(url, data=json.dumps(data).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (local URL validated by caller)
        return resp.status


def emergency_stop(info, get=http_json, post=post_json, kill=kill_tree, start_time=process_start_time,
                   state_path=STATE):
    """Hardware emergency: stop OUR GPU work now. Pending items of ours are deleted, a running item of ours is
    interrupted; a ComfyUI we started ourselves is closed. Nothing of other users is touched."""
    actions = []
    if not info:
        return actions
    server = info.get('server')
    try:
        q = get(server.rstrip('/') + '/queue', 5.0)
        pending = [item[1] for item in q.get('queue_pending', []) if _ours(item)]
        if pending:
            post(server.rstrip('/') + '/queue', {'delete': pending})
            actions.append(f'bekleyen {len(pending)} is silindi')
        if any(_ours(item) for item in q.get('queue_running', [])):
            post(server.rstrip('/') + '/interrupt', {})
            actions.append('calisan is durduruldu')
    except Exception as exc:  # noqa: BLE001 - best effort; the process kill below still applies
        actions.append(f'kuyruk erisilemedi: {type(exc).__name__}')
    if info.get('owned'):
        state = read_state(state_path)
        if owned_alive(state, start_time) and state.get('pid') == info.get('pid'):
            kill(state['pid'])
            if not owned_alive(state, start_time) and not server_alive(server, get):
                state.update(closed_at=_now(), close_reason='hardware_emergency')
                write_state(state, state_path)
                actions.append('kendi baslattigimiz ComfyUI kapatildi')
            else:
                actions.append('ComfyUI kapanisi dogrulanamadi')
    return actions

