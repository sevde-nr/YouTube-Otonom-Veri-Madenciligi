"""Scene-level automatic QA for generated motion clips, with targeted regeneration.

Each clip is decoded to small grayscale frames (FFmpeg) and measured with simple, explainable
signals: duration/resolution, exposure, contrast, motion energy, frozen frames, flicker spikes
and near-duplicate scenes. A failing clip is MOVED (never deleted) to motion_clips/rejected/
and only that scene is regenerated with the next attempt number (new deterministic seed),
up to max_attempts_per_scene from config/video_engines.json.

Thresholds in config/scene_qa.json are HEURISTIC and UNCALIBRATED. Not checked automatically:
readable text / gibberish glyphs, object morphing, semantic match to the narration. Human visual
review stays mandatory; this gate only blocks clearly broken clips.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from security_utils import require_local_url  # noqa: E402
from visual_quality import dark_subject_ok, image_precheck, subject_metrics  # noqa: E402
from asset_fingerprint import (  # noqa: E402
    canonical_hash,
    check_asset, clip_fingerprint, image_fingerprint, mismatches, read_sidecar, script_hash, sha256_file,
    renderer_identity, supersede, workflow_identity,
)

CONFIG = ROOT / 'config' / 'scene_qa.json'
PLAN = ROOT / 'outputs' / 'visual_planning' / 'scene_visual_plan.json'
IMAGES = ROOT / 'outputs' / 'visual_assets' / 'images'
CLIPS = ROOT / 'outputs' / 'visual_assets' / 'motion_clips'
REPORT = ROOT / 'outputs' / 'visual_assets' / 'scene_qa_report.json'
FRAME_W, FRAME_H = 36, 64
REQUIRED_THRESHOLDS = ('min_duration_ratio', 'luma_min', 'luma_max', 'contrast_min', 'motion_min', 'motion_max',
                       'freeze_eps', 'frozen_ratio_max', 'spike_factor', 'spike_abs', 'spikes_max',
                       'duplicate_distance_min')
NOT_CHECKED = ['readable text / gibberish glyphs', 'object or face morphing',
               'semantic match between clip and narration', 'factual correctness']


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'src' / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config(path=CONFIG):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    thr = cfg.get('thresholds', {})
    missing = [k for k in REQUIRED_THRESHOLDS if k not in thr]
    if missing:
        raise ValueError('scene_qa.json eksik esik: ' + ', '.join(missing))
    if not (0 <= thr['luma_min'] < thr['luma_max'] <= 255 and 0 < thr['motion_min'] < thr['motion_max']):
        raise ValueError('scene_qa.json esikleri tutarsiz.')
    return cfg


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def probe(path: Path) -> dict:
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=width,height,avg_frame_rate:format=duration', '-of', 'json', str(path)],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f'ffprobe okuyamadi: {path.name}: {out.stderr.strip()[:300]}')
    data = json.loads(out.stdout)
    if not data.get('streams'):
        raise RuntimeError(f'Video akisi yok: {path.name}')
    stream = data['streams'][0]
    num, _, den = stream.get('avg_frame_rate', '0/1').partition('/')
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {'width': int(stream['width']), 'height': int(stream['height']), 'fps': round(fps, 3),
            'duration': float(data.get('format', {}).get('duration') or 0.0)}


def gray_frames(path: Path, w=FRAME_W, h=FRAME_H, max_frames=None) -> np.ndarray:
    cmd = ['ffmpeg', '-v', 'error', '-i', str(path), '-vf', f'scale={w}:{h}:flags=area,format=gray']
    if max_frames:
        cmd += ['-frames:v', str(max_frames)]
    out = subprocess.run(cmd + ['-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True)
    if out.returncode != 0:
        raise RuntimeError(f'Kare cozulemedi: {path.name}: {out.stderr.decode(errors="replace")[:300]}')
    n = len(out.stdout) // (w * h)
    if n == 0:
        raise RuntimeError(f'Hic kare yok: {path.name}')
    return np.frombuffer(out.stdout[:n * w * h], dtype=np.uint8).reshape(n, h, w).astype(np.float32)


def frame_metrics(frames: np.ndarray, thr: dict, input_frame: np.ndarray | None = None) -> dict:
    luma = frames.mean(axis=(1, 2))
    diffs = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2)) if len(frames) > 1 else np.zeros(1)
    median = float(np.median(diffs))
    spike_limit = max(thr['spike_abs'], thr['spike_factor'] * median)
    metrics = {
        'frames_analyzed': int(len(frames)),
        'luma_mean': round(float(luma.mean()), 2),
        'luma_min_frame': round(float(luma.min()), 2),
        'luma_max_frame': round(float(luma.max()), 2),
        'contrast_mean': round(float(frames.std(axis=(1, 2)).mean()), 2),
        'motion_mean': round(float(diffs.mean()), 3),
        'motion_median': round(median, 3),
        'frozen_ratio': round(float((diffs < thr['freeze_eps']).mean()), 3),
        'flicker_spikes': int((diffs > spike_limit).sum()),
        'start_end_change': round(float(np.abs(frames[0] - frames[-1]).mean()), 3),
    }
    metrics.update(subject_metrics(frames))
    if input_frame is not None:
        # I2V should keep the exposure of its input image (LTX tended to flood dark skies with light).
        metrics['first_frame_vs_input'] = round(float(np.abs(frames[0] - input_frame).mean()), 3)
        metrics['input_luma'] = round(float(input_frame.mean()), 2)
        metrics['input_luma_drift'] = round(abs(float(luma.mean()) - float(input_frame.mean())), 2)
    return metrics


def evaluate(info: dict, metrics: dict, expected: dict, thr: dict) -> list[str]:
    failures = []
    if expected.get('width') and (info['width'], info['height']) != (expected['width'], expected['height']):
        failures.append(f"cozunurluk {info['width']}x{info['height']} != {expected['width']}x{expected['height']}")
    min_duration = expected.get('seconds', 0) * thr['min_duration_ratio']
    if info['duration'] < min_duration:
        failures.append(f"sure {info['duration']:.2f} sn < {min_duration:.2f} sn")
    if metrics['luma_mean'] < thr['luma_min']:
        # Object-focused rule for dark compositions: allowed only if a large, bright subject is visible
        # in every frame. Motion, frozen-frame, flicker and exposure-drift checks still apply unchanged.
        subject_rule = {'subject_area_min': thr.get('dark_subject_area_min', 1.0),
                        'subject_luma_min': thr.get('dark_subject_luma_min', 256)}
        if not dark_subject_ok(metrics, subject_rule):
            failures.append(f"cok karanlik (luma {metrics['luma_mean']}; nesne alani {metrics.get('subject_area_min')}, "
                            f"nesne parlakligi {metrics.get('subject_luma')})")
    if metrics['luma_mean'] > thr['luma_max']:
        failures.append(f"asiri parlak (luma {metrics['luma_mean']})")
    if metrics['contrast_mean'] < thr['contrast_min']:
        failures.append(f"duz/bos goruntu (kontrast {metrics['contrast_mean']})")
    if metrics['motion_mean'] < thr['motion_min']:
        failures.append(f"hareket yok/statik (hareket {metrics['motion_mean']})")
    if metrics['motion_mean'] > thr['motion_max']:
        failures.append(f"kaotik hareket (hareket {metrics['motion_mean']})")
    if metrics['frozen_ratio'] > thr['frozen_ratio_max']:
        failures.append(f"donmus kare orani {metrics['frozen_ratio']}")
    if metrics['flicker_spikes'] > thr['spikes_max']:
        failures.append(f"titreme/ani sicrama {metrics['flicker_spikes']}")
    drift_max = thr.get('input_luma_drift_max')
    if drift_max is not None and metrics.get('input_luma_drift') is not None and metrics['input_luma_drift'] > drift_max:
        failures.append(f"kaynak gorsele gore asiri isik degisimi (luma farki {metrics['input_luma_drift']})")
    return failures


def analyze_clip(path: Path, expected: dict, thr: dict, input_image: Path | None = None) -> dict:
    info = probe(path)
    frames = gray_frames(path)
    input_frame = gray_frames(input_image, max_frames=1)[0] if input_image and Path(input_image).is_file() else None
    metrics = frame_metrics(frames, thr, input_frame)
    failures = evaluate(info, metrics, expected, thr)
    return {'sha256': sha256(path), 'probe': info, 'metrics': metrics, 'failures': failures,
            'passed': not failures, 'signature': frames.mean(axis=0)}


def signature_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


def sidecar_attempt(clip: Path) -> int | None:
    side = clip.with_suffix('.json')
    if side.is_file():
        try:
            return int(json.loads(side.read_text(encoding='utf-8')).get('attempt'))
        except (ValueError, TypeError, json.JSONDecodeError):
            return None
    return None


def reject(clip: Path, scene_id: int, attempt: int) -> Path:
    """Move (never delete) a failed clip and its sidecar to rejected/."""
    target_dir = clip.parent / 'rejected'
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    target = target_dir / f'scene_{scene_id:02d}_a{attempt}_{stamp}.mp4'
    shutil.move(str(clip), str(target))
    side = clip.with_suffix('.json')
    if side.is_file():
        shutil.move(str(side), str(target.with_suffix('.json')))
    return target


def _public(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != 'signature'}


def run(scenes: list[dict], thr: dict, expected: dict, max_attempts: int,
        generate: Callable[[dict, Path, Path, int], dict] | None, video_key: str,
        clips_dir: Path = CLIPS, images_dir: Path = IMAGES, report_path: Path = REPORT,
        analyze: Callable = analyze_clip, engine: str | None = None,
        asset_check: Callable[[dict, Path, Path], tuple] | None = None,
        needs_image: Callable[[dict], bool] | None = None, precheck: Callable[[Path], dict] | None = None,
        recover: Callable[[str, int], dict | None] | None = None,
        fallback: Callable[[dict, str, str], dict | None] | None = None, fallback_attempts: int = 0) -> dict:
    """QA every scene; regenerate only failing/missing scenes (generate=None -> check only).

    fallback(scene, reason, stage) may return a scene patch ({'engine': ..., ...}) with an ALTERNATIVE method for
    this one scene when the planned engine is exhausted (stage 'exhausted') or its source image was rejected
    (stage 'image_rejected'). Thresholds are unchanged; the alternative gets `fallback_attempts` extra attempts.
    """
    prior, prior_fb = {}, {}
    if report_path.is_file():
        old = json.loads(report_path.read_text(encoding='utf-8'))
        if old.get('video_key') == video_key:
            prior = {s['scene_id']: s.get('attempts', []) for s in old.get('scenes', [])}
            prior_fb = {s['scene_id']: s['fallback'] for s in old.get('scenes', []) if s.get('fallback')}
    state = {}
    for scene in scenes:
        n = scene['scene_id']
        state[n] = {'scene_id': n, 'attempts': list(prior.get(n, [])), 'status': 'pending', 'result': None}
        if n in prior_fb:
            state[n]['fallback'] = prior_fb[n]

    def used(n):
        return max([a['attempt'] for a in state[n]['attempts'] if isinstance(a.get('attempt'), int)] or [0])

    def switch(st, scene, reason, stage):
        """Activate the alternative method for this scene; returns the patched scene or None."""
        if fallback is None or fallback_attempts <= 0 or 'fallback' in st:
            return None
        patch = fallback(scene, reason, stage)
        if not patch:
            return None
        st['fallback'] = {'from': scene.get('engine') or engine, 'to': patch['engine'], 'stage': stage,
                          'reason': reason, 'first_attempt': used(scene['scene_id']) + 1, 'scene_patch': patch}
        patched = dict(scene, **patch)
        if asset_check is not None:
            st['fingerprint'] = asset_check(patched, images_dir / f"scene_{scene['scene_id']:02d}.png",
                                            clips_dir / f"scene_{scene['scene_id']:02d}.mp4")[1]
        return patched

    def process(scene, force_regenerate_reason=None):
        n = scene['scene_id']
        st = state[n]
        if st.get('fallback'):
            scene = dict(scene, **st['fallback']['scene_patch'])
        clip = clips_dir / f'scene_{n:02d}.mp4'
        image = images_dir / f'scene_{n:02d}.png'
        pending_reason = force_regenerate_reason
        if asset_check is not None and 'fingerprint' not in st:
            image_problems, expected_fp, clip_problems = asset_check(scene, image, clip)
            st['fingerprint'] = expected_fp
            if image_problems and Path(image).is_file() and (needs_image is None or needs_image(scene)):
                st.update(status='stale_image', reason='gorsel bu plana ait degil: ' + '; '.join(image_problems))
                return
            if clip.is_file() and clip_problems:
                reason = 'eski/uyumsuz klip: ' + '; '.join(clip_problems)
                if generate is None:
                    st.update(status='stale_clip', reason=reason)
                    return
                # Not a QA failure of this job: move it away without consuming an attempt.
                st['superseded'] = supersede([clip, clip.with_suffix('.json')], clips_dir / 'superseded', reason)
        while True:
            if clip.is_file() and pending_reason is None:
                attempt = sidecar_attempt(clip) or max(used(n), 1)
                try:
                    # A procedural clip has no source image: never compare it with a stale/unrelated PNG.
                    source = image if (image.is_file() and (needs_image is None or needs_image(scene))) else None
                    res = analyze(clip, expected, thr, source)
                except Exception as exc:  # undecodable clip is a failure, not a crash
                    res = {'passed': False, 'failures': [f'analiz hatasi: {exc}'], 'sha256': None, 'signature': None}
                st['attempts'].append({'attempt': attempt, 'passed': res['passed'], 'failures': res['failures'],
                                       'sha256': res.get('sha256'), 'metrics': res.get('metrics')})
                if res['passed']:
                    st.update(status='passed', result=res)
                    return
                pending_reason = '; '.join(res['failures'])
            if generate is None:
                st.update(status='failed' if clip.is_file() else 'missing', reason=pending_reason)
                return
            if clip.is_file():
                st['attempts'][-1]['rejected_to'] = str(reject(clip, n, sidecar_attempt(clip) or max(used(n), 1)))
            next_attempt = used(n) + 1
            fb = st.get('fallback')
            cap = max_attempts if not fb else fb['first_attempt'] - 1 + fallback_attempts
            if next_attempt > cap:
                patched = switch(st, scene, pending_reason, 'exhausted')
                if patched is not None:
                    scene = patched
                    continue
                st.update(status='needs_human', reason=(f'{max_attempts} deneme sonrasi gecemedi: {pending_reason}'
                          if not fb else f"{max_attempts} deneme + {fallback_attempts} alternatif ({fb['to']}) "
                          f"denemesi sonrasi gecemedi: {pending_reason}"))
                return
            uses_image = needs_image is None or needs_image(scene)
            if uses_image and not image.is_file():
                st.update(status='missing_image', reason=f'{image.name} yok; once goruntu adimi')
                return
            if uses_image and precheck is not None and 'image_precheck' not in st:
                st['image_precheck'] = precheck(image)
                if not st['image_precheck']['passed']:
                    # Do not spend a slow video generation on an unsuitable source image.
                    reason = 'kaynak gorsel on kontrolu: ' + '; '.join(st['image_precheck']['failures'])
                    patched = switch(st, scene, reason, 'image_rejected')
                    if patched is not None:
                        scene = patched
                        continue
                    st.update(status='image_rejected', reason=reason)
                    return
            if fb:
                k = next_attempt - fb['first_attempt']
                recovery = {'causes': [f"alternatif:{fb['to']}"], 'camera_variant': k, 'procedural_variation': k}
            else:
                recovery = recover(pending_reason, next_attempt) if (recover and pending_reason and used(n) > 0) else None
            try:
                call = dict(scene, _recovery=recovery) if recovery else dict(scene)
                if fb:
                    call['_fallback'] = True
                generate(call, image, clip, next_attempt)
                if recovery:
                    st.setdefault('recoveries', []).append({'attempt': next_attempt, **recovery})
            except Exception as exc:
                st['attempts'].append({'attempt': next_attempt, 'passed': False,
                                       'failures': [f'uretim hatasi: {type(exc).__name__}: {exc}']})
                pending_reason = 'uretim hatasi'
                continue
            pending_reason = None

    by_id = {s['scene_id']: s for s in scenes}
    engine_of = (lambda sc: sc.get('engine') or engine)
    for scene in scenes:
        process(scene)
    # Near-duplicate scenes: regenerate the later one (bounded by the same attempt cap).
    for _ in range(max_attempts):
        passed = [n for n in sorted(state) if state[n]['status'] == 'passed']
        dup = None
        for i, a in enumerate(passed):
            for b in passed[i + 1:]:
                dist = signature_distance(state[a]['result']['signature'], state[b]['result']['signature'])
                if dist < thr['duplicate_distance_min']:
                    dup = (a, b, dist)
                    break
            if dup:
                break
        if not dup:
            break
        a, b, dist = dup
        reason = f'sahne {a} ile neredeyse ayni (mesafe {dist:.2f})'
        state[b]['attempts'][-1].update(passed=False, failures=[reason])
        if generate is None:
            state[b].update(status='failed', reason=reason)
            continue
        state[b]['status'] = 'pending'
        process(by_id[b], force_regenerate_reason=reason)

    scenes_out = []
    for n in sorted(state):
        st = state[n]
        res = st.get('result') or {}
        scenes_out.append({'scene_id': n, 'status': st['status'], 'reason': st.get('reason'),
                           'clip': str(clips_dir / f'scene_{n:02d}.mp4') if st['status'] == 'passed' else None,
                           'sha256': res.get('sha256') if st['status'] == 'passed' else None,
                           'metrics': res.get('metrics'), 'attempts': st['attempts'],
                           'fingerprint': st.get('fingerprint') if st['status'] == 'passed' else None,
                           'superseded': st.get('superseded'),
                           'engine': (st['fallback']['to'] if st.get('fallback') else engine_of(by_id[n])),
                           'image_precheck': st.get('image_precheck'), 'recoveries': st.get('recoveries'),
                           'fallback': st.get('fallback')})
    report = {
        'schema_version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'video_key': video_key,
        'engine': engine, 'mode': 'check_only' if generate is None else 'check_and_regenerate',
        'max_attempts_per_scene': max_attempts, 'expected': expected, 'thresholds': thr,
        'thresholds_status': 'heuristic_uncalibrated', 'not_checked_automatically': NOT_CHECKED,
        'all_passed': all(s['status'] == 'passed' for s in scenes_out), 'human_visual_review': 'REQUIRED',
        'scenes': scenes_out,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report


def gate(clips: list[Path], report_path: Path = REPORT, video_key: str | None = None,
         fingerprints: dict | None = None) -> list[str]:
    """Problems that block assembly: missing/foreign report, failed scene, stale or changed clip."""
    if not report_path.is_file():
        return [f'sahne QA raporu yok: {report_path}']
    report = json.loads(report_path.read_text(encoding='utf-8'))
    by_id = {s['scene_id']: s for s in report.get('scenes', [])}
    problems = []
    if video_key is not None and report.get('video_key') != video_key:
        return [f'sahne QA raporu baska bir plana ait (video_key {report.get("video_key")} != {video_key})']
    for index, clip in enumerate(clips, start=1):
        expected = (fingerprints or {}).get(index)
        if expected is None:
            continue
        entry = by_id.get(index) or {}
        side = read_sidecar(clip.with_suffix('.json')) or {}
        if mismatches(expected, entry.get('fingerprint')) or mismatches(expected, side.get('fingerprint')):
            problems.append(f'sahne {index}: klip/QA kaydi mevcut senaryo ve ayarlarla eslesmiyor')
    for index, clip in enumerate(clips, start=1):
        entry = by_id.get(index)
        if not entry or entry.get('status') != 'passed':
            problems.append(f'sahne {index}: QA gecmedi ({(entry or {}).get("status", "raporda yok")})')
        elif not clip.is_file() or sha256(clip) != entry.get('sha256'):
            problems.append(f'sahne {index}: klip QA sonrasi degismis veya yok')
    return problems


DRAFT = ROOT / 'outputs' / 'content_generation' / 'video_script_draft.json'


def scene_engine(scene: dict, cfg: dict, default: str) -> str:
    engine = scene.get('engine') or default
    if engine not in cfg['engines']:
        raise SystemExit(f"Sahne {scene.get('scene_id')}: bilinmeyen motor {engine}")
    return engine


def is_procedural(cfg: dict, engine: str) -> bool:
    return cfg['engines'][engine].get('type') == 'procedural'


def make_asset_check(plan: dict, cfg: dict, engine: str):
    """(scene, image, clip) -> (image_problems, expected_clip_fingerprint, clip_problems); per-scene engine."""
    image_cfg = cfg.get('image_engine', {})
    image_wf = workflow_identity(ROOT / image_cfg.get('workflow', 'workflows/flux_schnell_t2i.json'))
    negative_default = cfg.get('default_negative_prompt', '')
    identities = {}

    def identity(name):
        if name not in identities:
            ecfg = cfg['engines'][name]
            identities[name] = (renderer_identity(ROOT / ecfg['renderer']) if ecfg.get('renderer')
                                else workflow_identity(ROOT / ecfg['workflow']))
        return identities[name]

    def check(scene, image, clip):
        name = scene_engine(scene, cfg, engine)
        params = dict(cfg['engines'][name]['params'])
        if is_procedural(cfg, name):
            image_problems, image_sha = [], None
            params['procedural_spec_sha256'] = canonical_hash(scene.get('procedural'))
            import visual_profile
            params = visual_profile.procedural_params(params)  # profile quality is part of the identity
        else:
            expected_image = image_fingerprint(plan, scene, image_wf, image_cfg.get('width', 576), image_cfg.get('height', 1024))
            image_problems = check_asset(Path(image), Path(image).with_suffix('.json'), expected_image)
            image_sha = sha256_file(image) if Path(image).is_file() else None
        expected_clip = clip_fingerprint(plan, scene, name, identity(name), params, image_sha,
                                         (scene.get('negative_prompt_en') or negative_default).strip())
        return image_problems, expected_clip, check_asset(Path(clip), Path(clip).with_suffix('.json'), expected_clip)
    return check


def recovery_for(reason: str, attempt: int, cfg: dict | None = None) -> dict | None:
    """Cause-based, bounded recovery for the NEXT attempt (not just a new seed).

    static / frozen  -> explicit motion wording + higher LTX img_compression (less locked to the still)
    near duplicate   -> different composition wording; procedural scenes get a bounded layout variation
    too dark         -> gamma-lifted copy of the source image
    exposure drift   -> wording that keeps lighting constant
    flicker          -> wording for steady exposure
    """
    rc = (cfg or {}).get('recovery', {})
    level = max(0, attempt - 2)  # attempt 2 -> first level, attempt 3 -> second level
    text = reason or ''
    out = {'causes': [], 'prompt_prefix': '', 'params': {}}
    if 'hareket' in text or 'donmus' in text:
        steps = rc.get('motion_img_compression', [45, 55])
        out['causes'].append('static')
        out['prompt_prefix'] += 'Clearly visible, continuous motion through the whole shot. '
        out['params']['img_compression'] = steps[min(level, len(steps) - 1)]
    if 'karanlik' in text:
        gammas = rc.get('dark_input_gamma', [1.3, 1.5])
        out['causes'].append('dark')
        out['input_gamma'] = gammas[min(level, len(gammas) - 1)]
    if 'isik degisimi' in text:
        out['causes'].append('exposure_drift')
        out['prompt_prefix'] += 'Lighting and exposure stay constant; the background keeps its original brightness. '
    if 'neredeyse ayni' in text:
        out['causes'].append('duplicate')
        out['prompt_prefix'] += 'A clearly different composition, framing and colour mood from the other scenes. '
        out['procedural_variation'] = level + 1  # procedural engine: mirror/rotation/palette change (29.vary)
    if 'titreme' in text:
        out['causes'].append('flicker')
        out['prompt_prefix'] += 'Steady exposure, no flicker. '
    return out if out['causes'] else None


def fallback_for(scene: dict, reason: str, stage: str, cfg: dict, default: str) -> dict | None:
    """Scene-appropriate alternative method (config `fallback`), or None.

    exhausted       -> image engines (LTX/Wan): virtual camera move over the approved source image
    image_rejected  -> the scene's curated `fallback_procedural` spec (e.g. a star field instead of a tiny star)
    """
    fb = cfg.get('fallback') or {}
    if not fb.get('enabled'):
        return None
    planned = scene.get('engine') or default
    if stage == 'exhausted':
        target = (fb.get('after_exhausted') or {}).get(planned)
        if target and target in cfg['engines'] and target != planned:
            return {'engine': target}
        if scene.get('fallback_procedural') and planned != 'procedural':
            return {'engine': 'procedural', 'procedural': scene['fallback_procedural']}
        return None
    if stage == 'image_rejected' and fb.get('on_image_rejected') == 'fallback_procedural' \
            and scene.get('fallback_procedural') and 'procedural' in cfg['engines']:
        return {'engine': 'procedural', 'procedural': scene['fallback_procedural']}
    return None


def allowed_patch(scene: dict, patch: dict, cfg: dict, default: str) -> bool:
    """A recorded fallback is honoured only if config would have produced exactly this patch."""
    return any(fallback_for(scene, '', stage, cfg, default) == patch for stage in ('exhausted', 'image_rejected'))


def recorded_fallbacks(report_path: Path, video_key: str | None) -> dict:
    if not report_path or not Path(report_path).is_file():
        return {}
    report = json.loads(Path(report_path).read_text(encoding='utf-8'))
    if video_key is not None and report.get('video_key') != video_key:
        return {}
    return {s['scene_id']: s['fallback']['scene_patch'] for s in report.get('scenes', []) if s.get('fallback')}


def expected_fingerprints(plan: dict, cfg: dict, engine: str, images_dir: Path = IMAGES,
                          report_path: Path | None = None, video_key: str | None = None) -> dict:
    """Expected clip fingerprints for every scene (engine per scene, `engine` as default).
    With report_path: a valid recorded per-scene fallback (alternative method) replaces the planned engine."""
    check = make_asset_check(plan, cfg, engine)
    patches = recorded_fallbacks(report_path, video_key) if report_path else {}
    out = {}
    for s in plan['scenes']:
        patch = patches.get(s['scene_id'])
        scene = dict(s, **patch) if patch and allowed_patch(s, patch, cfg, engine) else s
        out[s['scene_id']] = check(scene, images_dir / f"scene_{s['scene_id']:02d}.png", Path('-'))[1]
    return out


def main():
    parser = argparse.ArgumentParser(description='Sahne bazli klip QA + yalniz hatali sahneyi yeniden uretme')
    parser.add_argument('--engine', default=None)
    parser.add_argument('--server', default='http://127.0.0.1:8188')
    parser.add_argument('--plan', type=Path, default=PLAN)
    parser.add_argument('--video-key', default=None)
    parser.add_argument('--check-only', action='store_true', help='ComfyUI cagirmadan yalniz mevcut klipleri denetle')
    parser.add_argument('--scene', type=int, action='append', help='Yalniz bu sahne(ler) (tek sahne denemesi)')
    args = parser.parse_args()
    engines = _load('video_engines', '24_video_engines.py')
    cfg = engines.load_config()
    engine = args.engine or cfg['default_engine']
    if engine not in cfg['engines'] or not (engine in engines.ENGINES or is_procedural(cfg, engine)):
        raise SystemExit(f'Bilinmeyen motor: {engine}')
    params = cfg['engines'][engine]['params']
    expected = {'seconds': round(engines.clip_seconds(params), 3), 'width': params.get('width'),
                'height': params.get('height')}
    qa_cfg = load_config()
    thr = qa_cfg['thresholds']
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    draft = json.loads(DRAFT.read_text(encoding='utf-8')) if DRAFT.is_file() else None
    if (plan.get('audio_first') or (draft or {}).get('audio_first')) and \
            (draft is None or plan.get('script_sha256') != script_hash(draft)):
        raise SystemExit('Sahne plani mevcut senaryoya ait degil; once `python auto_shorts.py prepare`.')
    key = args.video_key or hashlib.sha256(args.plan.read_bytes()).hexdigest()[:16]
    measured: dict[str, list] = {}
    asset_check = make_asset_check(plan, cfg, engine)
    generate = None
    if not args.check_only:
        server = require_local_url(args.server, 'ComfyUI')
        todo = [s for s in plan['scenes'] if not args.scene or s['scene_id'] in args.scene]
        print('Sure TAHMINI:', json.dumps(engines.estimate_plan(cfg, todo, engine, CLIPS), ensure_ascii=False))

        def generate(scene, image, out, attempt):
            recovery = scene.get('_recovery')
            base = {k: v for k, v in scene.items() if k not in ('_recovery', '_fallback')}
            _, expected_fp, _ = asset_check(base, image, out)
            name = scene_engine(base, cfg, engine)
            rep = engines.generate_scene(name, cfg, base, image, out, key, attempt, server,
                                         fingerprint=expected_fp, recovery=recovery,
                                         fallback=bool(scene.get('_fallback')))
            measured.setdefault(name, []).append(rep['generation_seconds'])
            print(f"Sahne {base['scene_id']} ({name}) deneme {attempt}: uretildi {rep['generation_seconds']} sn"
                  + (f" | kurtarma: {', '.join(recovery['causes'])}" if recovery else ''))
            return rep
    scenes = [s for s in plan['scenes'] if not args.scene or s['scene_id'] in args.scene]
    if not scenes:
        raise SystemExit('Secilen sahne planda yok.')
    report_path = REPORT if not args.scene else REPORT.with_name('scene_qa_report_partial.json')
    report = run(scenes, thr, expected, cfg['max_attempts_per_scene'], generate, key, engine=engine,
                 report_path=report_path, asset_check=asset_check,
                 needs_image=lambda sc: not is_procedural(cfg, scene_engine(sc, cfg, engine)),
                 precheck=lambda img: image_precheck(img, qa_cfg.get('image_precheck')),
                 recover=lambda reason, attempt: recovery_for(reason, attempt, cfg),
                 fallback=lambda sc, reason, stage: fallback_for(sc, reason, stage, cfg, engine),
                 fallback_attempts=int((cfg.get('fallback') or {}).get('max_attempts', 0))
                 if (cfg.get('fallback') or {}).get('enabled') and not args.check_only else 0)
    if measured:
        report['measured_generation'] = {n: {'clips': len(v), 'seconds_total': round(sum(v), 2)} for n, v in measured.items()}
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        print('GERCEK OLCUM (bu calisma):', json.dumps(report['measured_generation'], ensure_ascii=False))
    for s in report['scenes']:
        print(f"Sahne {s['scene_id']}: {s['status']}" + (f" ({s['reason']})" if s.get('reason') else ''))
    print('Rapor:', report_path, '(kismi deneme; compose kapisi tam raporu ister)' if args.scene else '')
    sys.exit(0 if report['all_passed'] else 1)


if __name__ == '__main__':
    main()
