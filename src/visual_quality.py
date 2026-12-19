"""Object-focused visual measurements shared by the image pre-check (13, 25) and clip QA (25).

Global averages are misleading for a bright subject on a dark background (a Moon in the night sky):
the frame is 'dark' although the subject is clearly visible. These helpers locate the bright subject
and measure its size and brightness, so dark scenes can be judged by the subject instead of the
average, WITHOUT relaxing the other checks (motion, frozen frames, flicker, exposure drift).

Thresholds live in config/scene_qa.json and are heuristic. Calibration (2026-12-16) used the 7 real
FLUX images and 20 real LTX clips of the first Moon-phases job plus the user's visual review.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

IMAGE_W, IMAGE_H = 72, 128

DEFAULT_PRECHECK = {'dark_pixel_level': 20, 'dark_background_ratio': 0.5, 'subject_area_min': 0.03,
                    'dark_ratio_max': 0.95, 'luma_min': 25, 'luma_max': 235, 'contrast_min': 12}
DEFAULT_DARK_SUBJECT = {'subject_area_min': 0.04, 'subject_luma_min': 120}


def gray_image(path: Path, w=IMAGE_W, h=IMAGE_H) -> np.ndarray:
    out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-frames:v', '1', '-vf',
                          f'scale={w}:{h}:flags=area,format=gray', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
                         capture_output=True)
    if out.returncode != 0 or len(out.stdout) < w * h:
        raise RuntimeError(f'Goruntu okunamadi: {Path(path).name}: {out.stderr.decode(errors="replace")[:200]}')
    return np.frombuffer(out.stdout[:w * h], dtype=np.uint8).reshape(h, w).astype(np.float32)


def subject_mask(frame: np.ndarray) -> np.ndarray:
    """Bright subject relative to the background (at least 60 and 40 above the median)."""
    return frame > max(60.0, float(np.median(frame)) + 40.0)


def subject_metrics(frames: np.ndarray, dark_level: float = 20) -> dict:
    frames = frames if frames.ndim == 3 else frames[None]
    masks = np.stack([subject_mask(f) for f in frames])
    areas = masks.mean(axis=(1, 2))
    lumas = [float(f[m].mean()) for f, m in zip(frames, masks) if m.any()]
    return {'subject_area': round(float(areas.mean()), 4), 'subject_area_min': round(float(areas.min()), 4),
            'subject_luma': round(float(np.mean(lumas)), 1) if lumas else 0.0,
            'dark_ratio': round(float((frames < dark_level).mean()), 3)}


def image_precheck(path: Path, cfg: dict | None = None) -> dict:
    """Is this source image worth sending to the (slow) video model? Returns metrics + failures."""
    c = dict(DEFAULT_PRECHECK, **(cfg or {}))
    frame = gray_image(path)
    m = subject_metrics(frame, c['dark_pixel_level'])
    m.update(luma_mean=round(float(frame.mean()), 1), contrast=round(float(frame.std()), 1))
    failures = []
    if m['dark_ratio'] >= c['dark_background_ratio']:
        # Dark-background composition: judge the subject, not the average.
        if m['subject_area'] < c['subject_area_min']:
            failures.append(f"ana nesne cok kucuk (alan {m['subject_area']:.3f} < {c['subject_area_min']})")
        if m['dark_ratio'] > c['dark_ratio_max']:
            failures.append(f"goruntunun neredeyse tamami karanlik (oran {m['dark_ratio']})")
    else:
        if not c['luma_min'] <= m['luma_mean'] <= c['luma_max']:
            failures.append(f"pozlama uygun degil (luma {m['luma_mean']})")
    if m['contrast'] < c['contrast_min']:
        failures.append(f"duz/bos goruntu (kontrast {m['contrast']})")
    return {'metrics': m, 'failures': failures, 'passed': not failures, 'config': c}


def dark_subject_ok(metrics: dict, cfg: dict | None = None) -> bool:
    """A globally dark clip is acceptable only if a large, bright subject is visible in every frame."""
    c = dict(DEFAULT_DARK_SUBJECT, **(cfg or {}))
    return (metrics.get('subject_area_min', 0) >= c['subject_area_min']
            and metrics.get('subject_luma', 0) >= c['subject_luma_min'])
