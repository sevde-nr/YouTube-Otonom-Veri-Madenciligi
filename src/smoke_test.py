"""Smoke test for the unattended GPU path. NO upload, NO YouTube/API call, NO change to production files.

Checks, in order: run lock (never alongside autopilot) -> thermal start check -> active thermal monitor ->
ComfyUI auto-start/reuse + model visibility -> optional single FLUX image (576x1024) -> safe shutdown of a
ComfyUI that THIS test started -> report. Output only under outputs/smoke_test/<stamp>/.
(Runtime state files of the guards - automation/thermal_state.json, automation/comfyui_owned.json - are updated
as in any run; production outputs, jobs, queue and the upload index are not touched.)

Exit codes: 0 ok, 4 another run holds the lock, 5 ComfyUI not ready, 7 thermal stop, 2 other error.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import autopilot as ap  # noqa: E402
import comfy_runtime  # noqa: E402
import hw_guard  # noqa: E402

OUT = ROOT / 'outputs' / 'smoke_test'
PROMPT = ('A bright full Moon filling most of a vertical frame, detailed craters, soft rim light, '
          'deep blue night sky, clean educational illustration')


def _flux_module():
    spec = importlib.util.spec_from_file_location('smoke_flux', ROOT / 'src' / '13_visual_asset_generator.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def generate_one(server, out_dir, timeout=900):
    flux = _flux_module()
    defaults = flux.image_engine_defaults()
    workflow = ROOT / defaults.get('workflow', 'workflows/flux_schnell_t2i.json')
    template = flux.load_json(workflow)
    flux.validate_api_workflow(template)
    target = out_dir / 'smoke_flux_576x1024.png'
    t0 = time.time()
    rec = flux.generate_scene(server, template, {'scene_id': 99, 'image_prompt_en': PROMPT}, target,
                              int(defaults.get('width', 576)), int(defaults.get('height', 1024)), timeout)
    return {'seconds': round(time.time() - t0, 1), 'output': str(target), 'exists': target.is_file(),
            'bytes': target.stat().st_size if target.is_file() else 0, 'workflow': str(workflow),
            'seed': rec.get('seed') if isinstance(rec, dict) else None}


def run(generate=True, hold_seconds=30, deps=None, out_root=OUT, log=print):
    """deps (tests): hw_config, check_start, monitor, ensure_ready, shutdown, processes, generate, sleep, lock_path."""
    deps = deps or {}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out_dir = Path(out_root) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {'started_at_utc': datetime.now(timezone.utc).isoformat(), 'upload': 'YOK (smoke test)',
              'generate': generate, 'steps': {}, 'ok': False}
    sleep = deps.get('sleep', time.sleep)
    lock = ap.RunLock(deps.get('lock_path', ap.LOCK))
    monitor = info = None
    holder = {}
    code = 2
    try:
        lock.acquire({'smoke_test': True})
    except ap.AutopilotStop as exc:
        report['result'] = f'kilit: {exc}'
        code = 4
        _finish(report, out_dir, code, log)
        return code
    try:
        cfg = deps.get('hw_config') or hw_guard.load_config()
        start = (deps.get('check_start') or (lambda: hw_guard.check_start(cfg)))()
        report['steps']['thermal_start'] = {'ok': start['ok'], 'problems': start['problems'],
                                            'gpu_temp_c': [s.get('gpu_temp_c') for s in start['samples'] if s]}
        if not start['ok']:
            raise hw_guard.ThermalStop('; '.join(start['problems']))
        report['steps']['cpu_temperature'] = (deps.get('cpu') or (lambda: hw_guard.cpu_temperature(cfg)))()

        def emergency(state, reason):
            holder['emergency'] = comfy_runtime.emergency_stop(holder.get('comfy'))
        monitor = (deps.get('monitor') or (lambda: hw_guard.Monitor(cfg, on_emergency=emergency)))().start()
        log('Termal izleme basladi.')
        t0 = time.time()
        info = (deps.get('ensure_ready') or comfy_runtime.ensure_ready)()
        holder['comfy'] = info
        report['steps']['comfyui'] = {k: info.get(k) for k in ('action', 'owned', 'pid', 'models_verified',
                                                              'extra_model_paths_config', 'extra_model_paths_generated')}
        report['steps']['comfyui']['ready_seconds'] = round(time.time() - t0, 1)
        log(f"ComfyUI hazir: {info.get('action')} | modeller dogrulandi: {info.get('models_verified')}")
        monitor.wait_until_safe()
        if generate:
            report['steps']['flux_image'] = (deps.get('generate') or generate_one)(info['server'], out_dir)
            log(f"FLUX gorseli: {report['steps']['flux_image'].get('output')} "
                f"({report['steps']['flux_image'].get('seconds')} sn)")
        else:
            end = time.time() + max(0, int(hold_seconds))
            while time.time() < end:  # idle hold: proves the monitor keeps sampling while ComfyUI is up
                monitor.wait_until_safe()
                sleep(1)
        if monitor.state in ('emergency', 'stop'):
            raise hw_guard.ThermalStop(monitor.policy.reason)
        report['ok'] = True
        report['result'] = 'smoke test TAMAM'
        code = 0
    except hw_guard.ThermalStop as exc:
        report['result'] = f'donanim guvenligi: {exc}'
        code = 7
    except comfy_runtime.ComfyUIError as exc:
        report['result'] = f'ComfyUI: {exc}'
        code = 5
    except Exception as exc:  # noqa: BLE001 - reported, never hidden
        report['result'] = f'hata: {type(exc).__name__}: {str(exc)[:400]}'
        code = 2
    finally:
        if monitor is not None:
            monitor.stop()
            report['hardware'] = monitor.summary()
            try:
                report['hardware']['timeline_csv'] = str(monitor.write_timeline(out_dir / 'hw_timeline.csv'))
            except OSError as exc:
                report['hardware']['timeline_csv'] = f'yazilamadi: {type(exc).__name__}'
            if holder.get('emergency'):
                report['hardware']['emergency_actions'] = holder['emergency']
        if info:
            try:
                report['comfyui_shutdown'] = (deps.get('shutdown') or comfy_runtime.shutdown)(info)
            except Exception as exc:  # noqa: BLE001
                report['comfyui_shutdown'] = f'hata: {type(exc).__name__}'
            if info.get('owned'):
                try:
                    left = (deps.get('processes') or comfy_runtime.comfy_processes)()
                    report['comfyui_processes_after'] = len(left)
                except Exception as exc:  # noqa: BLE001
                    report['comfyui_processes_after'] = f'okunamadi: {type(exc).__name__}'
        lock.release()
        _finish(report, out_dir, code, log)
    return code


def _finish(report, out_dir, code, log):
    report['exit_code'] = code
    report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    path = out_dir / 'smoke_report.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)
    hw = report.get('hardware') or {}
    temp = hw.get('gpu_temp_c')
    log(f"Sonuc: {report.get('result')} | kod {code}")
    if hw:
        log(f"Donanim: ornek {hw.get('samples')} | GPU max {temp.get('max') if isinstance(temp, dict) else temp} C | "
            f"durum {hw.get('final_state')}")
    if 'comfyui_shutdown' in report:
        log(f"ComfyUI kapanis: {report['comfyui_shutdown']} | kalan ComfyUI sureci: "
            f"{report.get('comfyui_processes_after', 'kontrol edilmedi (bizim baslatmadigimiz surec)')}")
    log(f'Rapor: {path}')
