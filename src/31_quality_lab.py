"""Controlled visual-quality experiments with the INSTALLED models only (no download, no upload).

One factor at a time against a baseline, on a few fixed scenes (config/quality_experiments.json):
  FLUX source image 576x1024 vs 720x1280; LTX steps 8/12/16; LTX 704x1248; LTX 24 fps.
Measured per job: wall time, peak VRAM and RAM in use (ComfyUI /system_stats polled every second, plus
nvidia-smi when present), automatic metrics (sharpness at native AND at a common scale, so a larger frame
only scores higher if it really has more detail; the unchanged scene-QA metrics for clips).
Outputs go to outputs/quality_lab/<time>/ only: never the production folders, never the upload path.
Human ratings (ratings.csv) decide; `summarize` proposes the best quality/cost variant but changes no config.

  python src/31_quality_lab.py plan
  python src/31_quality_lab.py run [--only flux|ltx] [--scenes 2]
  python src/31_quality_lab.py summarize --run outputs/quality_lab/<time> [--ratings ratings.csv]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import autopilot as ap  # noqa: E402
import comfy_runtime  # noqa: E402

CONFIG = ROOT / 'config' / 'quality_experiments.json'
LAB = ROOT / 'outputs' / 'quality_lab'
COMMON = (576, 1024)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'src' / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config(path=CONFIG):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    for v in cfg['ltx']['variants']:
        p = dict(cfg['ltx']['base'], **{k: v[k] for k in v if k not in ('id', 'source', 'note')})
        if p['width'] % 32 or p['height'] % 32:
            raise ValueError(f"{v['id']}: LTX genislik/yukseklik 32'nin kati olmali.")
        if (p['frames'] - 1) % 8:
            raise ValueError(f"{v['id']}: LTX kare sayisi 8n+1 olmali.")
    return cfg


def ltx_params(cfg, variant):
    return dict(cfg['ltx']['base'], **{k: variant[k] for k in variant if k not in ('id', 'source', 'note')})


def scenes(cfg, limit=None):
    sg = _load('lab_script', '10_script_generation.py')
    planner = _load('lab_planner', '12_scene_visual_planner.py')
    out = []
    for i, ref in enumerate(cfg['scenes'][:limit] if limit else cfg['scenes'], 1):
        beat = sg.SHORT_SCRIPTS[ref['topic']]['beats'][ref['beat']]
        image, video = planner.build_prompts(beat['visual'], ref['topic'])
        out.append({'scene_id': i, 'topic': ref['topic'], 'beat': ref['beat'], 'text': beat['text'],
                    'image_prompt_en': image, 'video_prompt_en': video, 'negative_prompt_en': planner.NEGATIVE})
    return out


def jobs(cfg, scene_list, only=None):
    """Ordered job list: all FLUX first, then all LTX (model switches once)."""
    out = []
    if only in (None, 'flux'):
        out += [{'kind': 'flux', 'variant': v, 'scene': s} for v in cfg['flux']['variants'] for s in scene_list]
    if only in (None, 'ltx'):
        out += [{'kind': 'ltx', 'variant': v, 'scene': s} for s in scene_list for v in cfg['ltx']['variants']]
    return out


def estimate(cfg, job_list):
    est = cfg.get('estimate_seconds', {})
    total = 0.0
    for j in job_list:
        key = j['variant']['id']
        total += float(est.get(key, est.get(j['kind'], 60)))
    return round(total)


# ------------------------------------------------------------------ measurement
def gray(path, w, h, frame_filter=None):
    vf = (frame_filter + ',' if frame_filter else '') + f'scale={w}:{h}:flags=area,format=gray'
    out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-vf', vf, '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
                         capture_output=True)
    if out.returncode != 0 or len(out.stdout) < w * h:
        raise RuntimeError(f'Okunamadi: {Path(path).name}')
    return np.frombuffer(out.stdout, np.uint8)[: (len(out.stdout) // (w * h)) * w * h].reshape(-1, h, w).astype(np.float32)


def laplacian_var(img):
    lap = img[1:-1, :-2] + img[1:-1, 2:] + img[:-2, 1:-1] + img[2:, 1:-1] - 4 * img[1:-1, 1:-1]
    return float(lap.var())


def native_size(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height',
                          '-of', 'csv=p=0', str(path)], capture_output=True, text=True, check=True).stdout.strip()
    w, h = out.split(',')[:2]
    return int(w), int(h)


def sharpness(path, every=None):
    """Laplacian variance at native size and at the common 576x1024 scale (detail that survives downscale)."""
    w, h = native_size(path)
    sel = f"select='not(mod(n\\,{every}))'" if every else None
    native = [laplacian_var(f) for f in gray(path, w, h, sel)]
    common = [laplacian_var(f) for f in gray(path, *COMMON, sel)]
    return {'native_size': f'{w}x{h}', 'sharpness_native': round(statistics.mean(native), 2),
            'sharpness_common_576x1024': round(statistics.mean(common), 2), 'frames_measured': len(native)}


class ResourceMonitor:
    """Peak VRAM/RAM in use while one job runs (device-level, so it includes everything on the GPU)."""

    def __init__(self, server, get=comfy_runtime.http_json, interval=1.0, smi=None):
        self.server, self.get, self.interval = server, get, interval
        self.smi = smi if smi is not None else shutil.which('nvidia-smi')
        self.vram_total = self.ram_total = None
        self.vram_free_min = self.ram_free_min = None
        self.smi_used_max = None
        self._stop = threading.Event()
        self._thread = None

    def sample(self):
        try:
            st = self.get(self.server.rstrip('/') + '/system_stats', 3.0)
            dev = (st.get('devices') or [{}])[0]
            sysinfo = st.get('system') or {}
            if dev.get('vram_total'):
                self.vram_total = dev['vram_total']
                f = dev.get('vram_free')
                self.vram_free_min = f if self.vram_free_min is None else min(self.vram_free_min, f)
            if sysinfo.get('ram_total'):
                self.ram_total = sysinfo['ram_total']
                f = sysinfo.get('ram_free')
                self.ram_free_min = f if self.ram_free_min is None else min(self.ram_free_min, f)
        except Exception:
            pass
        if self.smi:
            try:
                out = subprocess.run([self.smi, '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                     capture_output=True, text=True, timeout=5).stdout.split()
                if out:
                    used = float(out[0])
                    self.smi_used_max = used if self.smi_used_max is None else max(self.smi_used_max, used)
            except Exception:
                pass

    def _loop(self):
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        self.sample()

    def result(self):
        mb = 1024 * 1024
        out = {'source': 'ComfyUI /system_stats (1 sn ornekleme)' + (' + nvidia-smi' if self.smi else '')}
        if self.vram_total and self.vram_free_min is not None:
            out.update(vram_total_mb=round(self.vram_total / mb), vram_peak_used_mb=round((self.vram_total - self.vram_free_min) / mb))
        if self.ram_total and self.ram_free_min is not None:
            out.update(ram_total_mb=round(self.ram_total / mb), ram_peak_used_mb=round((self.ram_total - self.ram_free_min) / mb))
        if self.smi_used_max is not None:
            out['nvidia_smi_peak_used_mb'] = round(self.smi_used_max)
        return out


# ------------------------------------------------------------------ jobs
def free_models(server, post=None):
    """Ask ComfyUI to unload models (between FLUX and LTX groups) so the next group's peak is its own."""
    import urllib.request
    if post is not None:
        return post(server)
    req = urllib.request.Request(server.rstrip('/') + '/free', data=json.dumps({'unload_models': True, 'free_memory': True}).encode(),
                                 headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=30):
        return True


def run_flux(job, out_dir, server, mods, timeout=900):
    v, s = job['variant'], job['scene']
    gen = mods['flux']
    template = json.loads((ROOT / 'workflows' / 'flux_schnell_t2i.json').read_text(encoding='utf-8-sig'))
    wf = gen.prepare_workflow(template=template, prompt=s['image_prompt_en'], scene_number=s['scene_id'],
                              width=int(v['width']), height=int(v['height']))
    wf[gen.find_single_node(wf, 'KSampler')]['inputs']['seed'] = 1000 + s['scene_id']  # same seed for every size
    wf[gen.find_single_node(wf, 'SaveImage')]['inputs']['filename_prefix'] = f"quality_lab/{v['id']}_s{s['scene_id']:02d}"
    out = out_dir / 'images' / f"{v['id']}_scene{s['scene_id']:02d}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    pid = gen.submit_prompt(server, wf)
    info = gen.wait_for_image(server, pid, timeout)
    gen.download_image(server, info, out)
    return out


def run_ltx(job, out_dir, server, mods, images, cfg, timeout=1800):
    v, s = job['variant'], job['scene']
    engines, comfy = mods['engines'], mods['comfy']
    source_id = v.get('source', cfg['ltx']['source_image_variant'])
    image = images.get((source_id, s['scene_id']))
    if not image or not Path(image).is_file():
        raise RuntimeError(f'Kaynak gorsel yok: {source_id} sahne {s["scene_id"]} (once FLUX deneyi)')
    params = ltx_params(cfg, v)
    template = json.loads((ROOT / 'workflows' / 'ltx_i2v_576x1024.json').read_text(encoding='utf-8-sig'))
    uploaded = comfy.upload_image(server, Path(image))
    wf = engines.ENGINES['ltx_i2v']().prepare(template, uploaded, s['video_prompt_en'], s['negative_prompt_en'],
                                              engines.scene_seed('quality_lab', s['scene_id'], 1), params,
                                              f"quality_lab/{v['id']}_s{s['scene_id']:02d}")
    pid = comfy.submit_workflow(server, wf)
    info = comfy.wait_for_video(server, pid, timeout)
    out = out_dir / 'clips' / f"{v['id']}_scene{s['scene_id']:02d}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    comfy.download_video(server, info, out)
    return out, params, Path(image)


def clip_metrics(path, params, image, mods):
    qa = mods['qa']
    thr = qa.load_config()['thresholds']
    expected = {'seconds': params['frames'] / params['fps'], 'width': params['width'], 'height': params['height']}
    res = qa.analyze_clip(path, expected, thr, image)
    m = {k: (round(float(x), 4) if isinstance(x, (int, float, np.floating)) else x) for k, x in res['metrics'].items()
         if not isinstance(x, (list, np.ndarray, dict))}
    return {'qa_passed': res['passed'], 'qa_failures': res['failures'], 'qa_metrics': m,
            **sharpness(path, every=max(1, params['frames'] // 8))}


def default_mods():
    return {'flux': _load('lab_flux', '13_visual_asset_generator.py'), 'engines': _load('lab_engines', '24_video_engines.py'),
            'comfy': _load('lab_comfy', '17_comfy_motion_batch.py'), 'qa': _load('lab_qa', '25_scene_qa.py')}


def images_from(run_dir):
    """Reuse FLUX images of an earlier lab run (for `run --only ltx`)."""
    out = {}
    for p in sorted((Path(run_dir) / 'images').glob('*_scene*.png')):
        variant, scene = p.stem.rsplit('_scene', 1)
        out[(variant, int(scene))] = p
    return out


def run(only=None, scene_limit=None, cfg=None, mods=None, comfy=comfy_runtime, monitor_cls=ResourceMonitor,
        out_root=LAB, free=free_models, reuse_images=None):
    cfg = cfg or load_config()
    mods = mods or default_mods()
    scene_list = scenes(cfg, scene_limit)
    job_list = jobs(cfg, scene_list, only)
    out_dir = Path(out_root) / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out_dir.mkdir(parents=True, exist_ok=False)
    report = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'config': cfg, 'scenes': scene_list,
              'estimate_seconds': estimate(cfg, job_list), 'jobs': [], 'upload': 'never (deney ciktisi)',
              'production_config_changed': False}
    print(f'{len(job_list)} is, tahmini ~{report["estimate_seconds"] // 60} dk (TAHMIN). Cikti: {out_dir}')
    lock = ap.RunLock(ap.LOCK)
    lock.acquire({'purpose': 'quality_lab'})  # never share the GPU with an autopilot production
    info = None
    images = images_from(reuse_images) if reuse_images else {}
    prev_kind = None
    try:
        info = comfy.ensure_ready()
        server = info['server']
        for j in job_list:
            if prev_kind and prev_kind != j['kind']:
                try:
                    free(server)
                except Exception:
                    pass
            prev_kind = j['kind']
            v, s = j['variant'], j['scene']
            rec = {'kind': j['kind'], 'variant': v['id'], 'scene_id': s['scene_id'], 'topic': s['topic']}
            t = time.time()
            try:
                with monitor_cls(server) as mon:
                    if j['kind'] == 'flux':
                        path = run_flux(j, out_dir, server, mods)
                        images[(v['id'], s['scene_id'])] = path
                    else:
                        path, params, image = run_ltx(j, out_dir, server, mods, images, cfg)
                rec.update(status='ok', seconds=round(time.time() - t, 2), file=str(path), resources=mon.result())
                if j['kind'] == 'flux':
                    rec['metrics'] = sharpness(path)
                    rec['params'] = {'width': v['width'], 'height': v['height'], 'seed': 1000 + s['scene_id']}
                else:
                    rec['params'] = params
                    rec['metrics'] = clip_metrics(path, params, image, mods)
            except Exception as exc:
                msg = f'{type(exc).__name__}: {str(exc)[:300]}'
                rec.update(status='failed', seconds=round(time.time() - t, 2), error=msg,
                           out_of_memory=any(k in msg.lower() for k in ('out of memory', 'oom', 'allocation')))
            report['jobs'].append(rec)
            print(f"{rec['kind']:<4} {rec['variant']:<16} sahne {rec['scene_id']} {rec['status']} {rec['seconds']} sn "
                  f"{(rec.get('resources') or {}).get('vram_peak_used_mb', '?')} MB VRAM")
            (out_dir / 'lab_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    finally:
        if info:
            report['comfyui_shutdown'] = comfy.shutdown(info)
        lock.release()
        (out_dir / 'lab_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    side_by_side(out_dir, report)
    write_ratings_template(out_dir, report)
    summarize(out_dir)
    return out_dir


def side_by_side(out_dir, report):
    """Per scene: LTX variants next to each other (same scaling, no upscale claims) for blind-ish viewing."""
    by_scene = {}
    for r in report['jobs']:
        if r['kind'] == 'ltx' and r['status'] == 'ok':
            by_scene.setdefault(r['scene_id'], []).append(r)
    for sid, rows in by_scene.items():
        if len(rows) < 2:
            continue
        inputs = []
        for r in rows:
            inputs += ['-i', r['file']]
        n = len(rows)
        filt = ';'.join(f'[{i}:v]fps=16,scale=288:512:flags=lanczos,setsar=1[v{i}]' for i in range(n))
        filt += ';' + ''.join(f'[v{i}]' for i in range(n)) + f'hstack=inputs={n}:shortest=1[out]'
        out = out_dir / f'compare_scene{sid:02d}.mp4'
        try:
            subprocess.run(['ffmpeg', '-v', 'error', '-y', *inputs, '-filter_complex', filt, '-map', '[out]', '-an',
                            '-pix_fmt', 'yuv420p', str(out)], check=True)
            (out_dir / f'compare_scene{sid:02d}.txt').write_text(
                'Soldan saga: ' + ', '.join(r['variant'] for r in rows) + '\n', encoding='utf-8')
        except subprocess.CalledProcessError:
            pass


def write_ratings_template(out_dir, report):
    with (out_dir / 'ratings.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['kind', 'variant', 'scene_id', 'file', 'realism_1_5', 'detail_1_5', 'motion_1_5', 'artifacts_1_5_high_is_clean', 'notes'])
        for r in report['jobs']:
            if r['status'] == 'ok':
                w.writerow([r['kind'], r['variant'], r['scene_id'], Path(r['file']).name, '', '', '', '', ''])


def _ratings(path):
    out = {}
    if not path or not Path(path).is_file():
        return out
    with Path(path).open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            vals = [float(row[k]) for k in ('realism_1_5', 'detail_1_5', 'motion_1_5', 'artifacts_1_5_high_is_clean')
                    if (row.get(k) or '').strip()]
            if vals:
                out.setdefault((row['kind'], row['variant']), []).append(statistics.mean(vals))
    return out


def summarize(run_dir, ratings_path=None, tolerance=0.25):
    run_dir = Path(run_dir)
    report = json.loads((run_dir / 'lab_report.json').read_text(encoding='utf-8'))
    ratings = _ratings(ratings_path or run_dir / 'ratings.csv')
    rows = {}
    for r in report['jobs']:
        rows.setdefault((r['kind'], r['variant']), []).append(r)
    table = []
    for (kind, var), rs in rows.items():
        ok = [r for r in rs if r['status'] == 'ok']
        secs = [r['seconds'] for r in ok]
        vram = [(r.get('resources') or {}).get('vram_peak_used_mb') for r in ok]
        ram = [(r.get('resources') or {}).get('ram_peak_used_mb') for r in ok]
        sharp = [r['metrics']['sharpness_common_576x1024'] for r in ok if r.get('metrics')]
        qa_pass = [r['metrics'].get('qa_passed') for r in ok if kind == 'ltx' and r.get('metrics')]
        rate = ratings.get((kind, var))
        table.append({'kind': kind, 'variant': var, 'ok': len(ok), 'failed': len(rs) - len(ok),
                      'oom': sum(1 for r in rs if r.get('out_of_memory')),
                      'median_seconds': round(statistics.median(secs), 1) if secs else None,
                      'max_vram_mb': max([x for x in vram if x is not None], default=None),
                      'max_ram_mb': max([x for x in ram if x is not None], default=None),
                      'mean_sharpness_common': round(statistics.mean(sharp), 1) if sharp else None,
                      'qa_pass': f'{sum(1 for q in qa_pass if q)}/{len(qa_pass)}' if kind == 'ltx' else None,
                      'human_rating': round(statistics.mean(rate), 2) if rate else None})
    rec = {}
    for kind in ('flux', 'ltx'):
        cands = [t for t in table if t['kind'] == kind and t['failed'] == 0 and t['human_rating'] is not None
                 and (kind == 'flux' or t['qa_pass'].split('/')[0] == t['qa_pass'].split('/')[1])]
        if not cands:
            rec[kind] = {'decision': 'kanit yetersiz', 'reason': 'insan puani olmayan veya hatali/QA basarisiz varyantlar secilmez'}
            continue
        best = max(c['human_rating'] for c in cands)
        good = [c for c in cands if c['human_rating'] >= best - tolerance]
        pick = min(good, key=lambda c: (c['median_seconds'] or 1e9, c['max_vram_mb'] or 1e9))
        rec[kind] = {'decision': pick['variant'], 'rating': pick['human_rating'], 'best_rating': best,
                     'reason': f'en iyi puana {tolerance} icinde olanlar arasinda en dusuk sure/VRAM'}
    out = {'table': table, 'recommendation': rec,
           'note': 'Oneri yalnizca rapordur; uretim ayarlari degistirilmedi. Otomatik metrikler insan puaninin yerine gecmez. '
                   'Keskinlik ortak 576x1024 olcekte karsilastirilir; buyutulmus goruntu gercek detay sayilmaz.'}
    (run_dir / 'summary.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    lines = ['| tur | varyant | ok/hata (OOM) | medyan sn | maks VRAM MB | maks RAM MB | keskinlik@576x1024 | QA | insan puani |',
             '|---|---|---|---|---|---|---|---|---|']
    for t in table:
        lines.append(f"| {t['kind']} | {t['variant']} | {t['ok']}/{t['failed']} ({t['oom']}) | {t['median_seconds']} | "
                     f"{t['max_vram_mb']} | {t['max_ram_mb']} | {t['mean_sharpness_common']} | {t['qa_pass'] or '-'} | {t['human_rating'] or '-'} |")
    lines += ['', 'Oneri: ' + json.dumps(rec, ensure_ascii=False), '', out['note']]
    (run_dir / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    return out


def procedural_compare(profile='cinematic_v2', topic=None, out_root=LAB, frames=None):
    """CPU only: every curated procedural scene rendered with baseline params and with the profile's procedural
    quality (anti-aliasing, surface relief), side by side, with measured render time."""
    import visual_profile
    sg = _load('lab_script2', '10_script_generation.py')
    pe = _load('lab_proc', '29_procedural_engine.py')
    base = json.loads((ROOT / 'config' / 'video_engines.json').read_text(encoding='utf-8'))['engines']['procedural']['params']
    if frames:
        base = dict(base, frames=int(frames))
    cand = visual_profile.procedural_params(base, profile)
    out_dir = Path(out_root) / ('procedural_' + profile + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for t, content in sg.SHORT_SCRIPTS.items():
        if topic and t != topic:
            continue
        for i, beat in enumerate(content['beats']):
            v = beat.get('visual') or {}
            if v.get('engine') != 'procedural':
                continue
            tag = f"{t.replace(' ', '_')}_b{i}"
            row = {'topic': t, 'beat': i, 'template': v['procedural']['template']}
            for label, prm in (('baseline', base), (profile, cand)):
                t0 = time.time()
                pe.render(v['procedural'], out_dir / f'{tag}_{label}.mp4', prm, 7)
                row[f'{label}_seconds'] = round(time.time() - t0, 1)
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(out_dir / f'{tag}_baseline.mp4'), '-i',
                            str(out_dir / f'{tag}_{profile}.mp4'), '-filter_complex', 'hstack', '-pix_fmt', 'yuv420p',
                            str(out_dir / f'{tag}_compare.mp4')], check=True)
            rows.append(row)
    rep = {'profile': profile, 'baseline_params': base, 'candidate_params': cand, 'scenes': rows,
           'note': 'Sol: mevcut (baseline), sag: aday profil. Yuklenmez; uretim ayari degismez.'}
    (out_dir / 'procedural_compare.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
    for r in rows:
        print(r)
    print('Cikti:', out_dir)
    return out_dir


def main():
    p = argparse.ArgumentParser(description='Kontrollu gorsel kalite deneyleri (yalniz kurulu modeller, yukleme yok)')
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('plan')
    r = sub.add_parser('run')
    r.add_argument('--only', choices=['flux', 'ltx'], default=None)
    r.add_argument('--scenes', type=int, default=None)
    r.add_argument('--images-from', type=Path, default=None, help='--only ltx icin onceki deneyin FLUX gorselleri')
    pc = sub.add_parser('procedural-compare', help='Prosedurel sahneler: mevcut vs aday profil (CPU)')
    pc.add_argument('--profile', default='cinematic_v2')
    pc.add_argument('--topic', default=None)
    s = sub.add_parser('summarize')
    s.add_argument('--run', type=Path, required=True)
    s.add_argument('--ratings', type=Path, default=None)
    a = p.parse_args()
    try:
        if a.cmd == 'plan':
            cfg = load_config()
            jl = jobs(cfg, scenes(cfg))
            for j in jl:
                print(j['kind'], j['variant']['id'], 'sahne', j['scene']['scene_id'], j['scene']['topic'])
            print(f'{len(jl)} is, tahmini ~{estimate(cfg, jl) // 60} dk (TAHMIN; olculmedi). Uretim ayarlari degismez.')
        elif a.cmd == 'procedural-compare':
            procedural_compare(a.profile, a.topic)
        elif a.cmd == 'run':
            run(a.only, a.scenes, reuse_images=a.images_from)
        else:
            summarize(a.run, a.ratings)
    except (RuntimeError, ValueError, ap.AutopilotStop, comfy_runtime.ComfyUIError) as exc:
        print('HATA:', exc, file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
