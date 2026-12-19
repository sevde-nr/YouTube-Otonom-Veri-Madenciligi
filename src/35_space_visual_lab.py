"""Space-scene visual quality experiment (CPU only, never uploads, never changes the active profile).

The same curated procedural space scenes (Earth / Moon / Sun / orbits) are rendered twice with the SAME
resolution, frame count, fps and seed:
  baseline  : current production parameters (config/video_engines.json -> procedural.params)
  space_v2  : the same + space_style=v2 (procedural Earth with continents/oceans/clouds/ice, atmosphere
              rim + halo, night-side city lights, ocean glint; Sun with limb darkening, granulation and
              corona; larger bodies in orbit views; one filmic grade) + supersample=2 anti-aliasing.
Because the resolution is identical, any difference comes from rendering, not from upscaling.

Per scene: both MP4s, a side-by-side MP4, a middle-frame comparison PNG, render time, the production scene
QA result (same thresholds as production, unchanged) and Laplacian sharpness. A rating form is written for
the human review; automatic metrics do not decide. Activation needs a separate, reviewed step.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

LAB = ROOT / 'outputs' / 'quality_lab'
SPACE_TEMPLATES = ('lit_sphere', 'orbit_top', 'lineup', 'eclipse', 'phase_view')
V2_EXTRA = {'space_style': 'v2', 'supersample': 2}
VARIANTS = ('baseline', 'space_v2')


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'src' / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def space_scenes(scripts: dict, topic: str | None = None) -> list[dict]:
    """Every curated procedural beat (or curated procedural fallback) that shows a space body."""
    out = []
    for t, content in scripts.items():
        if topic and t != topic:
            continue
        for i, beat in enumerate(content.get('beats', [])):
            v = beat.get('visual') or {}
            spec = v.get('procedural') if v.get('engine') == 'procedural' else v.get('fallback_procedural')
            if spec and spec.get('template') in SPACE_TEMPLATES:
                out.append({'topic': t, 'beat': i, 'tag': f"{t.replace(' ', '_')}_b{i}", 'spec': spec,
                            'text': beat.get('text', '')[:120]})
    return out


def variant_params(base: dict, frames: int | None = None) -> dict:
    base = dict(base)
    if frames:
        base['frames'] = int(frames)
    return {'baseline': base, 'space_v2': dict(base, **V2_EXTRA)}


def mid_frame(path: Path, w: int, h: int, index: int) -> np.ndarray:
    out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-vf', f"select='eq(n\\,{index})'", '-frames:v', '1',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True)
    if out.returncode != 0 or len(out.stdout) < w * h * 3:
        raise RuntimeError(f'Kare okunamadi: {path.name}')
    return np.frombuffer(out.stdout[:w * h * 3], np.uint8).reshape(h, w, 3)


def save_png(rgb: np.ndarray, path: Path) -> None:
    h, w = rgb.shape[:2]
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-i', '-',
                    str(path)], input=rgb.tobytes(), check=True)


def run_lab(out_root: Path = LAB, topic: str | None = None, frames: int | None = None, limit: int | None = None,
            mods: dict | None = None) -> Path:
    mods = mods or {'pe': _load('slab_pe', '29_procedural_engine.py'), 'sg': _load('slab_sg', '10_script_generation.py'),
                    'ql': _load('slab_ql', '31_quality_lab.py')}
    pe, sg, ql = mods['pe'], mods['sg'], mods['ql']
    qa = mods.get('qa') or _load('slab_qa', '25_scene_qa.py')
    base = json.loads((ROOT / 'config' / 'video_engines.json').read_text(encoding='utf-8'))['engines']['procedural']['params']
    params = variant_params(base, frames)
    scenes = space_scenes(sg.SHORT_SCRIPTS, topic)[:limit] if limit else space_scenes(sg.SHORT_SCRIPTS, topic)
    if not scenes:
        raise ValueError('Uzay sahnesi bulunamadi' + (f' (konu: {topic})' if topic else ''))
    out_dir = Path(out_root) / ('space_v2_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out_dir.mkdir(parents=True, exist_ok=False)
    w, h, n = int(base['width']), int(base['height']), int(params['baseline']['frames'])
    rows = []
    for sc in scenes:
        row = {k: sc[k] for k in ('topic', 'beat', 'tag', 'text')}
        row['template'] = sc['spec']['template']
        frames_mid = []
        for label in VARIANTS:
            path = out_dir / f"{sc['tag']}_{label}.mp4"
            t0 = time.time()
            pe.render(sc['spec'], path, params[label], 7)
            row[f'{label}_render_seconds'] = round(time.time() - t0, 1)
            m = ql.clip_metrics(path, params[label], None, {'qa': qa})
            row[label] = {'qa_passed': m['qa_passed'], 'qa_failures': m['qa_failures'],
                          'subject_area_min': m['qa_metrics'].get('subject_area_min'),
                          'motion_mean': m['qa_metrics'].get('motion_mean'),
                          'luma_mean': m['qa_metrics'].get('luma_mean'),
                          'sharpness_576x1024': m['sharpness_common_576x1024']}
            frames_mid.append(mid_frame(path, w, h, n // 2))
        save_png(np.hstack(frames_mid), out_dir / f"{sc['tag']}_compare.png")
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(out_dir / f"{sc['tag']}_baseline.mp4"), '-i',
                        str(out_dir / f"{sc['tag']}_space_v2.mp4"), '-filter_complex', 'hstack', '-c:v', 'libx264',
                        '-crf', '18', '-pix_fmt', 'yuv420p', str(out_dir / f"{sc['tag']}_compare.mp4")], check=True)
        rows.append(row)
    report = {
        'experiment': 'space_v2', 'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'baseline_params': params['baseline'], 'candidate_params': params['space_v2'], 'seed': 7,
        'same_resolution': True, 'scenes': rows,
        'qa_pass': {v: sum(r[v]['qa_passed'] for r in rows) for v in VARIANTS},
        'mean_render_seconds': {v: round(sum(r[f'{v}_render_seconds'] for r in rows) / len(rows), 1) for v in VARIANTS},
        'active_profile_changed': False, 'uploaded': False,
        'note': ('Ayni cozunurluk/kare/seed; fark yalniz isleme (render) yontemidir. Otomatik metrikler (QA, keskinlik) '
                 'karar vermez: keskinlik doku miktarini olcer, gercekcilik/bilimsel dogrulugu degil. Insan puani '
                 '(rating_form.csv) zorunlu. Aktif uretim profili DEGISMEDI.'),
    }
    (out_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    with (out_dir / 'rating_form.csv').open('w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['tag', 'topic', 'template', 'baseline_1to5', 'space_v2_1to5', 'scientific_issue', 'comment'])
        for r in rows:
            wr.writerow([r['tag'], r['topic'], r['template'], '', '', '', ''])
    lines = ['# Uzay sahneleri kalite deneyi (space_v2)', '', report['note'], '',
             f"Parametreler: {w}x{h}, {n} kare @ {base['fps']} fps, seed 7. Aday: {json.dumps(V2_EXTRA)}", '',
             '| Sahne | Sablon | QA mevcut | QA v2 | Nesne alani min (mevcut / v2) | Keskinlik (mevcut / v2) | Render sn (mevcut / v2) |',
             '|---|---|---|---|---|---|---|']
    for r in rows:
        b, c = r['baseline'], r['space_v2']
        lines.append(f"| {r['tag']} | {r['template']} | {'OK' if b['qa_passed'] else 'RED'} | {'OK' if c['qa_passed'] else 'RED'} | "
                     f"{b['subject_area_min']} / {c['subject_area_min']} | {b['sharpness_576x1024']} / {c['sharpness_576x1024']} | "
                     f"{r['baseline_render_seconds']} / {r['space_v2_render_seconds']} |")
    lines += ['', 'Her sahne: `<tag>_compare.png` (orta kare, sol mevcut / sag v2), `<tag>_compare.mp4` (yan yana).',
              'Puanlar `rating_form.csv` dosyasina girilir. Etkinlestirme ayri ve onayli bir adimdir.']
    (out_dir / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out_dir


def main():
    p = argparse.ArgumentParser(description='Uzay sahneleri: mevcut vs space_v2 (CPU, yukleme yok, profil degismez)')
    p.add_argument('--topic', default=None)
    p.add_argument('--frames', type=int, default=None, help='hizli deneme icin kare sayisi (varsayilan: uretim ayari)')
    p.add_argument('--limit', type=int, default=None)
    a = p.parse_args()
    bench = _load('slab_bench', '33_dm_benchmark.py')
    import autopilot as ap
    try:
        with bench.HeavyWork(what='space_visual_lab'):
            out = run_lab(topic=a.topic, frames=a.frames, limit=a.limit)
    except (ValueError, RuntimeError, ap.AutopilotStop) as exc:
        print('HATA:', exc, file=sys.stderr)
        sys.exit(2)
    print('Deney klasoru:', out)
    print(json.loads((out / 'report.json').read_text(encoding='utf-8'))['qa_pass'])


if __name__ == '__main__':
    main()
