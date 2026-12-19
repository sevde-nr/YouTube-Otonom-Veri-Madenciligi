"""Fingerprints that tie generated assets (images, clips, voice, QA reports) to the exact script and settings.

An asset is reusable only when its sidecar fingerprint equals the fingerprint expected for the CURRENT
script, scene, prompt, engine, workflow, model and resolution. Matching file names (scene_01.png) mean
nothing on their own. Stale assets are moved (never deleted) to a 'superseded' folder.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

MODEL_INPUT_KEYS = ('unet_name', 'ckpt_name', 'clip_name', 'clip_name1', 'clip_name2', 'vae_name', 'lora_name')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(str(text).encode('utf-8'))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(obj) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')))


def script_hash(draft: dict) -> str:
    """Narration + title + topic. Scene texts follow from narration and are hashed in the scene fingerprint."""
    return canonical_hash({'title': draft.get('title'), 'topic': draft.get('topic'),
                           'narration': ' '.join(str(draft.get('narration') or '').split())})


def workflow_models(workflow: dict) -> list[str]:
    """Model file names referenced by a ComfyUI API workflow (identity of the models in use)."""
    found = set()
    for node in workflow.values():
        if isinstance(node, dict):
            for key, value in (node.get('inputs') or {}).items():
                if key in MODEL_INPUT_KEYS and isinstance(value, str):
                    found.add(value)
    return sorted(found)


def workflow_identity(path: Path) -> dict:
    data = Path(path).read_bytes()
    workflow = json.loads(data.decode('utf-8-sig'))
    return {'workflow': Path(path).name, 'workflow_sha256': sha256_bytes(data), 'models': workflow_models(workflow)}


def renderer_identity(path: Path) -> dict:
    """Identity of a code renderer (procedural engine): its source hash; it uses no model weights."""
    return {'workflow': Path(path).name, 'workflow_sha256': sha256_file(Path(path)), 'models': []}


def image_fingerprint(plan: dict, scene: dict, workflow: dict, width: int, height: int) -> dict:
    return {'kind': 'image', 'script_sha256': plan.get('script_sha256'), 'scene_id': int(scene['scene_id']),
            'narration_segment_sha256': sha256_text(scene.get('narration_segment') or ''),
            'image_prompt_sha256': sha256_text(scene.get('image_prompt_en') or ''),
            'engine': 'flux_t2i', **workflow, 'width': int(width), 'height': int(height)}


def clip_fingerprint(plan: dict, scene: dict, engine: str, workflow: dict, params: dict, image_sha256: str,
                     negative_prompt: str) -> dict:
    return {'kind': 'clip', 'script_sha256': plan.get('script_sha256'), 'scene_id': int(scene['scene_id']),
            'narration_segment_sha256': sha256_text(scene.get('narration_segment') or ''),
            'video_prompt_sha256': sha256_text(scene.get('video_prompt_en') or scene.get('image_prompt_en') or ''),
            'negative_prompt_sha256': sha256_text(negative_prompt or ''),
            'engine': engine, **workflow, 'params': {k: v for k, v in sorted(params.items()) if k != 'scene_number'},
            'input_image_sha256': image_sha256}


def mismatches(expected: dict, actual: dict | None) -> list[str]:
    if not isinstance(actual, dict):
        return ['fingerprint yok']
    return sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))


def read_sidecar(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def check_asset(asset: Path, sidecar: Path, expected: dict) -> list[str]:
    """Reasons why `asset` may NOT be reused for `expected` ([] = reusable)."""
    if not asset.is_file():
        return ['dosya yok']
    side = read_sidecar(sidecar)
    if side is None:
        return ['sidecar yok veya okunamadi (eski/bilinmeyen uretim)']
    problems = mismatches(expected, side.get('fingerprint'))
    if side.get('sha256') and side['sha256'] != sha256_file(asset):
        problems.append('dosya sidecar sonrasi degismis')
    elif not side.get('sha256'):
        problems.append('sidecar dosya hash icermiyor')
    return problems


def supersede(paths: list[Path], target_dir: Path, reason: str) -> list[str]:
    """Move (never delete) stale files to target_dir/<timestamp>/ and log the reason there."""
    existing = [Path(p) for p in paths if Path(p).is_file()]
    if not existing:
        return []
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder = Path(target_dir) / stamp
    folder.mkdir(parents=True, exist_ok=False)
    moved = []
    for path in existing:
        target = folder / path.name
        size = path.stat().st_size
        shutil.move(str(path), str(target))
        if not target.is_file() or target.stat().st_size != size:
            raise RuntimeError(f'Arsive tasima dogrulanamadi: {path}')
        moved.append(str(target))
    (folder / 'superseded_reason.json').write_text(
        json.dumps({'reason': reason, 'moved': moved, 'at_utc': stamp}, ensure_ascii=False, indent=2),
        encoding='utf-8')
    return moved
