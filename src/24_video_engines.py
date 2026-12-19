"""Modular image-to-video engines on a local ComfyUI server (loopback only).

Engines (config/video_engines.json):
  * ltx_i2v : LTX-Video 2B 0.9.6 distilled, CheckpointLoaderSimple + LTXVImgToVideo (default candidate).
  * wan_i2v : Wan 2.1 I2V 14B GGUF via 17_comfy_motion_batch (expensive on 6 GB VRAM, never default).

Per-scene generation with deterministic seeds (video key, scene, attempt) so a single failed
scene can be regenerated without touching the others; attempts are capped by config.
Every clip gets a sidecar report (<clip>.json) with engine, parameters, seed and timings.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from security_utils import require_local_url  # noqa: E402

CONFIG = ROOT / 'config' / 'video_engines.json'
PLAN = ROOT / 'outputs' / 'visual_planning' / 'scene_visual_plan.json'
IMAGES = ROOT / 'outputs' / 'visual_assets' / 'images'
CLIPS = ROOT / 'outputs' / 'visual_assets' / 'motion_clips'


def _comfy():
    """Reuse the tested ComfyUI HTTP helpers of 17 (upload, submit, wait, download)."""
    spec = importlib.util.spec_from_file_location('comfy_motion', ROOT / 'src' / '17_comfy_motion_batch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config(path=CONFIG):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    if cfg['default_engine'] not in cfg['engines']:
        raise ValueError('default_engine engines icinde yok')
    if cfg['default_engine'] == 'wan_i2v':
        raise ValueError('Wan kalici varsayilan motor yapilamaz (proje karari).')
    if not 1 <= cfg['max_attempts_per_scene'] <= 5:
        raise ValueError('max_attempts_per_scene 1-5 olmali')
    return cfg


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def scene_seed(video_key, scene_number, attempt):
    digest = hashlib.sha256(f'{video_key}|{scene_number}|{attempt}'.encode()).hexdigest()
    return int(digest[:15], 16)


def nodes_by_class(workflow, class_type):
    return [nid for nid, node in workflow.items() if isinstance(node, dict) and node.get('class_type') == class_type]


def single(workflow, class_type):
    found = nodes_by_class(workflow, class_type)
    if len(found) != 1:
        raise ValueError(f'{class_type} icin tam 1 node bekleniyor, bulunan: {found}')
    return found[0]


class LTXImageToVideo:
    name = 'ltx_i2v'
    required = {'CheckpointLoaderSimple', 'CLIPLoader', 'LoadImage', 'LTXVPreprocess', 'LTXVConditioning',
                'LTXVImgToVideo', 'LTXVScheduler', 'SamplerCustom', 'VAEDecode', 'CreateVideo', 'SaveVideo'}

    def validate(self, workflow):
        if not isinstance(workflow, dict) or 'nodes' in workflow:
            raise ValueError('ComfyUI API-format workflow gerekli (editor formati degil).')
        missing = self.required - {n.get('class_type') for n in workflow.values() if isinstance(n, dict)}
        if missing:
            raise ValueError('LTX workflow eksik node: ' + ', '.join(sorted(missing)))
        cond = workflow[single(workflow, 'LTXVConditioning')]['inputs']
        for key in ('positive', 'negative'):
            ref = cond.get(key)
            if not (isinstance(ref, list) and workflow.get(str(ref[0]), {}).get('class_type') == 'CLIPTextEncode'):
                raise ValueError(f'LTXVConditioning.{key} bir CLIPTextEncode node\'una bagli olmali.')

    def prepare(self, template, image_name, positive, negative, seed, params, prefix):
        self.validate(template)
        wf = copy.deepcopy(template)
        cond = wf[single(wf, 'LTXVConditioning')]['inputs']
        wf[str(cond['positive'][0])]['inputs']['text'] = positive
        if negative.strip():
            wf[str(cond['negative'][0])]['inputs']['text'] = negative
        cond['frame_rate'] = float(params['fps'])
        wf[single(wf, 'LoadImage')]['inputs']['image'] = image_name
        i2v = wf[single(wf, 'LTXVImgToVideo')]['inputs']
        i2v.update(width=int(params['width']), height=int(params['height']), length=int(params['frames']), batch_size=1)
        wf[single(wf, 'LTXVScheduler')]['inputs']['steps'] = int(params['steps'])
        if 'img_compression' in params:  # recovery: more freedom from the still input -> more motion
            wf[single(wf, 'LTXVPreprocess')]['inputs']['img_compression'] = int(params['img_compression'])
        if 'strength' in params:
            i2v['strength'] = float(params['strength'])
        sampler = wf[single(wf, 'SamplerCustom')]['inputs']
        sampler['noise_seed'] = seed
        sampler['cfg'] = float(params.get('cfg', 1.0))
        wf[single(wf, 'CreateVideo')]['inputs']['fps'] = float(params['fps'])
        wf[single(wf, 'SaveVideo')]['inputs']['filename_prefix'] = prefix
        return wf


class WanImageToVideo:
    name = 'wan_i2v'

    def validate(self, workflow):
        _comfy().validate_workflow(workflow)

    def prepare(self, template, image_name, positive, negative, seed, params, prefix):
        comfy = _comfy()
        comfy.validate_workflow(template)
        wf = comfy.prepare_workflow(template, image_name, positive, negative, int(params.get('scene_number', 1)))
        wf[single(wf, 'KSampler')]['inputs']['seed'] = seed
        wf[single(wf, 'SaveVideo')]['inputs']['filename_prefix'] = prefix
        return wf


ENGINES = {'ltx_i2v': LTXImageToVideo, 'wan_i2v': WanImageToVideo}


def clip_seconds(params):
    return params['frames'] / params['fps']


def is_procedural(cfg, engine_name):
    return cfg['engines'].get(engine_name, {}).get('type') == 'procedural'


def adjusted_input(image_path, out_dir, gamma, tag):
    """Recovery for too-dark inputs: a gamma-lifted COPY of the source image (original untouched)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f'{Path(image_path).stem}_{tag}_g{gamma:g}.png'
    import subprocess
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(image_path), '-vf', f'eq=gamma={gamma}',
                    '-frames:v', '1', str(target)], check=True)
    return target


def render_procedural(engine_name, cfg, scene, out_path, video_key, attempt, fingerprint=None, recovery=None):
    spec = scene.get('procedural')
    if not spec:
        raise ValueError(f'Sahne {scene["scene_id"]}: prosedurel motor icin procedural tanimi yok.')
    engine_cfg = cfg['engines'][engine_name]
    spec_mod = importlib.util.spec_from_file_location('procedural_engine', ROOT / engine_cfg['renderer'])
    renderer = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(renderer)
    seed = scene_seed(video_key, scene['scene_id'], attempt)
    started = time.time()
    level = int((recovery or {}).get('procedural_variation') or 0)
    effective = renderer.vary(spec, level) if level else spec
    import visual_profile
    params = visual_profile.procedural_params(engine_cfg['params'])
    renderer.render(effective, out_path, params, seed % (2 ** 32))
    report = {'scene_id': scene['scene_id'], 'engine': engine_name, 'attempt': attempt, 'seed': seed,
              'params': params, 'procedural': spec, 'effective_procedural': effective,
              'recovery': recovery or None,
              'expected_clip_seconds': round(clip_seconds(engine_cfg['params']), 3), 'input_image': None,
              'output': str(out_path), 'generation_seconds': round(time.time() - started, 2),
              'bytes': out_path.stat().st_size, 'sha256': _sha256(out_path), 'fingerprint': fingerprint}
    out_path.with_suffix('.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report


def is_image_motion(cfg, engine_name):
    return cfg['engines'].get(engine_name, {}).get('type') == 'image_motion'


def render_image_motion(engine_name, cfg, scene, image_path, out_path, attempt, fingerprint=None, recovery=None):
    """Fallback: virtual camera move over the approved source image (CPU, 30_camera_motion.py)."""
    engine_cfg = cfg['engines'][engine_name]
    spec_mod = importlib.util.spec_from_file_location('camera_motion', ROOT / engine_cfg['renderer'])
    renderer = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(renderer)
    started = time.time()
    variant = int((recovery or {}).get('camera_variant') or 0)
    info = renderer.render(Path(image_path), out_path, engine_cfg['params'], variant)
    report = {'scene_id': scene['scene_id'], 'engine': engine_name, 'attempt': attempt, 'seed': None,
              'params': engine_cfg['params'], 'camera': info, 'recovery': recovery or None,
              'expected_clip_seconds': round(clip_seconds(engine_cfg['params']), 3), 'input_image': str(image_path),
              'output': str(out_path), 'generation_seconds': round(time.time() - started, 2),
              'bytes': out_path.stat().st_size, 'sha256': _sha256(out_path), 'fingerprint': fingerprint}
    out_path.with_suffix('.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report


def generate_scene(engine_name, cfg, scene, image_path, out_path, video_key, attempt, server, comfy=None,
                   timeout=1800, fingerprint=None, recovery=None, fallback=False):
    limit = cfg['max_attempts_per_scene'] + (int(cfg.get('fallback', {}).get('max_attempts', 0)) if fallback else 0)
    if attempt > limit:
        raise RuntimeError(f'Sahne {scene["scene_id"]}: deneme siniri ({limit}) asildi.')
    import hw_guard
    hw_guard.wait_if_paused()  # thermal pause/emergency published by the autopilot monitor (no-op without it)
    if is_procedural(cfg, engine_name):
        return render_procedural(engine_name, cfg, scene, out_path, video_key, attempt, fingerprint, recovery)
    if is_image_motion(cfg, engine_name):
        return render_image_motion(engine_name, cfg, scene, image_path, out_path, attempt, fingerprint, recovery)
    engine_cfg = cfg['engines'][engine_name]
    engine = ENGINES[engine_name]()
    template = json.loads((ROOT / engine_cfg['workflow']).read_text(encoding='utf-8-sig'))
    recovery = recovery or {}
    params = dict(engine_cfg['params'], scene_number=scene['scene_id'], **recovery.get('params', {}))
    positive = (recovery.get('prompt_prefix', '') + (scene.get('video_prompt_en') or scene.get('image_prompt_en') or '')).strip()
    if not positive:
        raise ValueError(f'Sahne {scene["scene_id"]}: video prompt yok.')
    negative = (scene.get('negative_prompt_en') or cfg.get('default_negative_prompt', '')).strip()
    seed = scene_seed(video_key, scene['scene_id'], attempt)
    comfy = comfy or _comfy()
    started = time.time()
    source_image = image_path
    if recovery.get('input_gamma'):
        source_image = adjusted_input(image_path, out_path.parent / 'recovery_inputs', recovery['input_gamma'], f'a{attempt}')
    uploaded = comfy.upload_image(server, source_image)
    workflow = engine.prepare(template, uploaded, positive, negative, seed, params,
                              f'autoshorts/{engine_name}_scene_{scene["scene_id"]:02d}_a{attempt}')
    prompt_id = comfy.submit_workflow(server, workflow)
    info = comfy.wait_for_video(server, prompt_id, timeout)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comfy.download_video(server, info, out_path)
    report = {'scene_id': scene['scene_id'], 'engine': engine_name, 'attempt': attempt, 'seed': seed,
              'params': {k: v for k, v in params.items() if k != 'scene_number'},
              'expected_clip_seconds': round(clip_seconds(engine_cfg['params']), 3),
              'positive_prompt': positive, 'negative_prompt': negative, 'input_image': str(image_path), 'effective_input_image': str(source_image), 'recovery': recovery or None,
              'output': str(out_path), 'prompt_id': prompt_id, 'generation_seconds': round(time.time() - started, 2),
              'bytes': out_path.stat().st_size, 'sha256': _sha256(out_path), 'fingerprint': fingerprint}
    out_path.with_suffix('.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report


def estimate(cfg, engine_name, n_scenes):
    p = cfg['engines'][engine_name]
    per = p.get('measured_seconds_per_clip')
    return {'engine': engine_name, 'scenes': n_scenes, 'clip_seconds': round(clip_seconds(p['params']), 3),
            'seconds_per_clip_previous_measurement': per,
            'estimated_total_minutes': round(n_scenes * per / 60, 1) if per else None,
            'note': 'Onceki deney olcumu; guncel sistemde dogrulanmadi.'}


def measured_history(clips_dir):
    """Real per-engine generation times from clip sidecars (current, rejected and superseded clips)."""
    times = {}
    clips_dir = Path(clips_dir)
    for folder in (clips_dir, clips_dir / 'rejected', clips_dir / 'superseded'):
        for side in sorted(folder.glob('*.json')) if folder.is_dir() else []:
            try:
                data = json.loads(side.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and data.get('engine') and isinstance(data.get('generation_seconds'), (int, float)):
                times.setdefault(data['engine'], []).append(float(data['generation_seconds']))
    return times


def estimate_plan(cfg, scenes, default_engine, clips_dir=None):
    """Per-engine ESTIMATE for the scenes to (re)generate. Measured medians from this machine are used when
    available; otherwise the engine's earlier experiment value. Estimate and measurement are kept apart."""
    history = measured_history(clips_dir) if clips_dir else {}
    counts = {}
    for sc in scenes:
        name = sc.get('engine') or default_engine
        counts[name] = counts.get(name, 0) + 1
    rows, total = [], 0.0
    for name, n in sorted(counts.items()):
        measured = sorted(history.get(name, []))
        if measured:
            per = measured[len(measured) // 2] if len(measured) % 2 else sum(measured[len(measured) // 2 - 1:len(measured) // 2 + 1]) / 2
            source = f'bu makinede olculen medyan ({len(measured)} klip)'
        else:
            per = cfg['engines'][name].get('measured_seconds_per_clip')
            source = 'eski deney degeri (bu makinede olculmedi)' if per else 'olcum yok'
        rows.append({'engine': name, 'scenes': n, 'seconds_per_clip': round(per, 2) if per else None, 'source': source,
                     'estimated_seconds': round(n * per, 1) if per else None})
        total += n * per if per else 0
    return {'kind': 'ESTIMATE', 'by_engine': rows, 'estimated_total_seconds_first_attempt': round(total, 1),
            'note': 'Tahmindir; yeniden denemeler haric. Gercek sure calisma sonunda ayrica raporlanir.'}


def main():
    parser = argparse.ArgumentParser(description='Moduler goruntuden videoya motor (ComfyUI, yalniz loopback)')
    parser.add_argument('--engine', default=None)
    parser.add_argument('--server', default='http://127.0.0.1:8188')
    parser.add_argument('--plan', type=Path, default=PLAN)
    parser.add_argument('--scene', type=int, action='append', help='Yalniz bu sahne(ler)i uret (tekrar uretim)')
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--video-key', default=None, help='Seed anahtari; varsayilan plan dosyasinin SHA256 on eki')
    parser.add_argument('--estimate-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    cfg = load_config()
    engine_name = args.engine or cfg['default_engine']
    if engine_name not in ENGINES or engine_name not in cfg['engines']:
        raise SystemExit(f'Bilinmeyen motor: {engine_name}')
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    scenes = [s for s in plan['scenes'] if not args.scene or s['scene_id'] in args.scene]
    print(json.dumps(estimate(cfg, engine_name, len(scenes)), ensure_ascii=False, indent=2))
    if args.estimate_only:
        return
    server = require_local_url(args.server, 'ComfyUI')
    key = args.video_key or hashlib.sha256(args.plan.read_bytes()).hexdigest()[:16]
    failures = 0
    for scene in scenes:
        n = scene['scene_id']
        out = CLIPS / f'scene_{n:02d}.mp4'
        if out.exists() and not args.overwrite and not args.scene:
            print(f'Sahne {n}: mevcut klip korunuyor.')
            continue
        image = IMAGES / f'scene_{n:02d}.png'
        if not image.exists():
            print(f'Sahne {n}: goruntu yok ({image.name}); once FLUX adimi.', file=sys.stderr)
            failures += 1
            continue
        try:
            rep = generate_scene(engine_name, cfg, scene, image, out, key, args.attempt, server)
            print(f'Sahne {n}: TAMAM {rep["generation_seconds"]} sn, seed {rep["seed"]}')
        except Exception as exc:  # one scene failing must not discard the others
            failures += 1
            print(f'Sahne {n}: HATA {type(exc).__name__}: {exc}', file=sys.stderr)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
