"""Camera motion from an approved still image (CPU; no GPU, no model).

Alternative for a scene whose image-to-video clips (LTX) failed QA (static / exposure drift / flicker...)
although its FLUX source image passed the pre-check. It renders a smooth, eased virtual camera move
(push-in, lateral pan, pull-out) over the SAME image, so lighting stays exactly that of the source
image and there is no generated content that could be wrong. The clip still goes through the unchanged clip QA
(motion, freeze, flicker, duration...). It does not add detail: zooming crops and resamples the source.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

VARIANTS = ('push_in', 'pan', 'pull_out')


def load_rgb(path: Path, w: int, h: int) -> np.ndarray:
    """Source image scaled to cover w x h and centre-cropped (FLUX output already is w x h)."""
    vf = f'scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}'
    out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-frames:v', '1', '-vf', vf,
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True)
    if out.returncode != 0 or len(out.stdout) < w * h * 3:
        raise RuntimeError(f'Kaynak gorsel okunamadi: {Path(path).name}: {out.stderr.decode(errors="replace")[:200]}')
    return np.frombuffer(out.stdout[:w * h * 3], dtype=np.uint8).reshape(h, w, 3).astype(np.float32)


def ease(t: float) -> float:
    return t * t * (3 - 2 * t)  # smoothstep: no jerk at start/end


def camera_path(variant: str, t: float, zoom: float, pan: float) -> tuple[float, float, float]:
    """(scale, cx, cy) in normalised source coordinates; scale = visible fraction of the source."""
    e = ease(t)
    focus_y = 0.42  # subjects are planned in the upper two thirds of the frame
    if variant == 'push_in':
        return 1.0 / (1.0 + (zoom - 1.0) * e), 0.5, 0.5 + (focus_y - 0.5) * e
    if variant == 'pull_out':
        return 1.0 / (1.0 + (zoom - 1.0) * (1 - e)), 0.5, focus_y + (0.5 - focus_y) * e
    if variant == 'pan':
        s = 1.0 / zoom
        half = (1 - s) / 2
        dx = min(pan, half)
        return s, 0.5 - dx + 2 * dx * e, focus_y + 0.04
    raise ValueError(f'bilinmeyen kamera hareketi: {variant}')


def sample(src: np.ndarray, scale: float, cx: float, cy: float, w: int, h: int) -> np.ndarray:
    """Bilinear resample of the visible window (kept inside the image) to w x h."""
    sh, sw = src.shape[:2]
    vis_w, vis_h = sw * scale, sh * scale
    x0 = float(np.clip(cx * sw - vis_w / 2, 0, sw - vis_w))
    y0 = float(np.clip(cy * sh - vis_h / 2, 0, sh - vis_h))
    xs = x0 + (np.arange(w) + 0.5) * vis_w / w - 0.5
    ys = y0 + (np.arange(h) + 0.5) * vis_h / h - 0.5
    xs, ys = np.clip(xs, 0, sw - 1), np.clip(ys, 0, sh - 1)
    xi, yi = np.minimum(xs.astype(int), sw - 2), np.minimum(ys.astype(int), sh - 2)
    fx, fy = (xs - xi)[None, :, None], (ys - yi)[:, None, None]
    a = src[yi][:, xi]
    b = src[yi][:, xi + 1]
    c = src[yi + 1][:, xi]
    d = src[yi + 1][:, xi + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def render(image: Path, out: Path, params: dict, variant: int | str = 0) -> dict:
    w, h, n, fps = int(params['width']), int(params['height']), int(params['frames']), float(params['fps'])
    name = variant if isinstance(variant, str) else VARIANTS[int(variant) % len(VARIANTS)]
    zoom, pan = float(params.get('zoom', 1.18)), float(params.get('pan', 0.07))
    src = load_rgb(Path(image), w, h)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps:g}',
           '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for i in range(n):
            scale, cx, cy = camera_path(name, i / max(n - 1, 1), zoom, pan)
            frame = sample(src, scale, cx, cy, w, h)
            proc.stdin.write(np.clip(frame + 0.5, 0, 255).astype(np.uint8).tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode(errors='replace')
        if proc.wait() != 0:
            raise RuntimeError('ffmpeg kodlama hatasi: ' + err[:300])
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stderr:
            proc.stderr.close()
    return {'variant': name, 'zoom': zoom, 'pan': pan, 'frames': n, 'output': str(out), 'adds_real_detail': False}


def main():
    parser = argparse.ArgumentParser(description='Onayli sabit gorselden kamera hareketi (CPU onizleme)')
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--variant', default='push_in', choices=VARIANTS)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f'Cikti zaten var (uzerine yazilmaz): {args.out}')
    print(json.dumps(render(args.image, args.out, {'width': 576, 'height': 1024, 'frames': 81, 'fps': 16},
                            args.variant), ensure_ascii=False))


if __name__ == '__main__':
    main()
