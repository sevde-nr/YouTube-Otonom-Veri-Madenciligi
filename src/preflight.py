"""Pre-production checks for unattended runs (read-only; installs and downloads nothing).

A failed check is SYSTEMIC: no topic can succeed until it is fixed, so the autopilot stops before spending GPU
time instead of trying other topics. Each check returns {'name', 'ok', 'detail'}.
ComfyUI models are verified separately (comfy_runtime.ensure_ready -> /object_info) because ComfyUI may still
have to be started.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
MIN_FREE_GB = 5.0
PY_MODULES = ('numpy', 'requests')
UPLOAD_MODULES = ('googleapiclient', 'google_auth_oauthlib', 'google.auth')


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, SRC / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _result(name, ok, detail):
    return {'name': name, 'ok': bool(ok), 'detail': detail}


def check_ffmpeg(which=shutil.which, run=subprocess.run):
    out = []
    for tool in ('ffmpeg', 'ffprobe'):
        path = which(tool)
        out.append(_result(tool, bool(path), path or f'{tool} PATH icinde bulunamadi'))
    if out[0]['ok']:
        try:
            filters = run(['ffmpeg', '-hide_banner', '-filters'], capture_output=True, text=True, timeout=30).stdout
            has = re.search(r'^\s*\S+\s+whisper\s', filters, re.M) is not None
            out.append(_result('ffmpeg_whisper_filtresi', has, 'var' if has else
                               'FFmpeg derlemesinde whisper filtresi yok (hizalama yapilamaz)'))
        except (OSError, subprocess.SubprocessError) as exc:
            out.append(_result('ffmpeg_whisper_filtresi', False, f'kontrol edilemedi: {type(exc).__name__}'))
    return out


def check_voice(cfg=None, voice=None):
    voice = voice or _load('voiceover_pf', '26_voiceover.py')
    cfg = cfg or voice.load_config()
    out = []
    w = cfg.get('whisper', {})
    if w.get('enabled', True):
        model = voice.resolve(w.get('model'), 'YTO_WHISPER_MODEL')
        ok = bool(model and model.is_file() and model.stat().st_size > 1_000_000)
        out.append(_result('whisper_modeli', ok, f'{model} ({model.stat().st_size} bayt)' if ok else
                           f'Whisper modeli yok veya bos: {model}'))
    engine = cfg.get('engine')
    if engine == 'kokoro':
        reason = voice.KokoroTTS().unavailable_reason(cfg)
        out.append(_result('kokoro', reason is None, 'hazir' if reason is None else reason))
        if reason is None:
            for key in ('model', 'voices'):
                path = voice.resolve(cfg['kokoro'].get(key), None)
                expected = (cfg['kokoro'].get('sha256') or {}).get(path.name) if path else None
                if expected:
                    ok = _sha256(path) == expected
                    out.append(_result(f'kokoro_{key}_sha256', ok, 'eslesti' if ok else f'{path.name} SHA256 farkli'))
    return out


def check_modules(names=PY_MODULES, finder=importlib.util.find_spec, label='python_paketi'):
    out = []
    for name in names:
        try:
            ok = finder(name) is not None
        except (ImportError, ValueError):
            ok = False
        out.append(_result(f'{label}:{name}', ok, 'var' if ok else f'{name} bu Python ortaminda yok ({sys.executable})'))
    return out


def check_files(paths):
    return [_result(f'dosya:{Path(p).name}', Path(p).is_file(), str(p) if Path(p).is_file() else f'yok: {p}')
            for p in paths]


def check_disk(path=ROOT, min_free_gb=MIN_FREE_GB, usage=shutil.disk_usage):
    free = usage(str(path)).free / 2**30
    return [_result('disk_bos_alan', free >= min_free_gb, f'{free:.1f} GB bos (asgari {min_free_gb} GB)')]


def run_all(include_upload=True, voice=None, which=shutil.which, run=subprocess.run, usage=shutil.disk_usage,
            finder=importlib.util.find_spec):
    engines = json.loads((ROOT / 'config' / 'video_engines.json').read_text(encoding='utf-8'))
    workflows = [ROOT / engines['image_engine']['workflow'], ROOT / engines['engines'][engines['default_engine']]['workflow']]
    results = (check_ffmpeg(which, run) + check_voice(voice=voice) + check_modules(PY_MODULES, finder)
               + (check_modules(UPLOAD_MODULES, finder, 'yukleme_paketi') if include_upload else [])
               + check_files(workflows) + check_disk(usage=usage))
    return {'ok': all(r['ok'] for r in results), 'checks': results,
            'failed': [f"{r['name']}: {r['detail']}" for r in results if not r['ok']]}


def main():
    report = run_all()
    for r in report['checks']:
        print(('TAMAM ' if r['ok'] else 'HATA  ') + r['name'] + ': ' + str(r['detail']))
    print('ON KONTROL:', 'GECTI' if report['ok'] else 'BASARISIZ')
    sys.exit(0 if report['ok'] else 1)


if __name__ == '__main__':
    main()
