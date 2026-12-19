"""Quality lab: one-factor plan, resource/measurement records, OOM handling, no production/upload side effects,
upscale is not counted as detail, and the quality/cost recommendation needs human ratings. ComfyUI is faked."""
import csv
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from _helpers import ROOT, load

import autopilot as ap  # noqa: E402

lab = load('ql_lab', 'src/31_quality_lab.py')
HAS_FFMPEG = bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))


def ff(*args):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', *args], check=True)


class FakeFlux:
    def __init__(self, real):
        self.real = real

    def prepare_workflow(self, **kw):
        self.size = (kw['width'], kw['height'])
        return self.real.prepare_workflow(**kw)

    def find_single_node(self, wf, cls):
        return self.real.find_single_node(wf, cls)

    def submit_prompt(self, server, wf):
        return 'p'

    def wait_for_image(self, server, pid, timeout):
        return {}

    def download_image(self, server, info, out):
        ff('-f', 'lavfi', '-i', f'testsrc2=s={self.size[0]}x{self.size[1]}', '-frames:v', '1', str(out))


class FakeComfy:
    def __init__(self):
        self.params = None

    def upload_image(self, server, path):
        return path.name

    def submit_workflow(self, server, wf):
        self.wf = wf
        return 'p'

    def wait_for_video(self, server, pid, timeout):
        if self.engines_params['width'] == 704:
            raise RuntimeError('CUDA out of memory. Tried to allocate 1.2 GiB')
        return {}

    def download_video(self, server, info, out):
        p = self.engines_params
        ff('-f', 'lavfi', '-i', f"testsrc2=s={p['width']}x{p['height']}:r={p['fps']}", '-frames:v', str(p['frames']),
           '-pix_fmt', 'yuv420p', str(out))


class Monitor:
    def __init__(self, server):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def result(self):
        return {'vram_peak_used_mb': 5200, 'ram_peak_used_mb': 9000}


@unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
class TestLab(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.saved_lock = ap.LOCK
        ap.LOCK = self.d / 'lock'

    def tearDown(self):
        ap.LOCK = self.saved_lock
        self.tmp.cleanup()

    def test_config_is_one_factor_and_valid(self):
        cfg = lab.load_config()
        base = cfg['ltx']['base']
        for v in cfg['ltx']['variants']:
            changed = {k for k in ('width', 'height', 'frames', 'fps', 'steps') if lab.ltx_params(cfg, v)[k] != base[k]}
            self.assertLessEqual(len(changed - {'width', 'height'} - ({'frames'} if 'fps' in changed else set())), 1, v['id'])
        ids = {v['id'] for v in cfg['ltx']['variants']}
        self.assertTrue({'ltx_s8', 'ltx_s12', 'ltx_s16', 'ltx_704x1248', 'ltx_24fps'} <= ids)
        self.assertEqual({(v['width'], v['height']) for v in cfg['flux']['variants']}, {(576, 1024), (720, 1280)})
        self.assertEqual(len(lab.jobs(cfg, lab.scenes(cfg))), 21)
        bad = json.loads(json.dumps(cfg))
        bad['ltx']['variants'].append({'id': 'x', 'frames': 100})
        p = self.d / 'bad.json'
        p.write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            lab.load_config(p)

    def test_upscale_is_not_reported_as_detail(self):
        small = self.d / 'small.png'
        big = self.d / 'big.png'
        ff('-f', 'lavfi', '-i', 'testsrc2=s=576x1024', '-frames:v', '1', str(small))
        ff('-i', str(small), '-vf', 'scale=1080:1920:flags=bicubic', str(big))
        a, b = lab.sharpness(small), lab.sharpness(big)
        # a plain upscale never scores as MORE detail at the common scale
        self.assertLessEqual(b['sharpness_common_576x1024'], a['sharpness_common_576x1024'] * 1.05)
        self.assertEqual(b['native_size'], '1080x1920')

    def test_run_records_measurements_oom_and_touches_nothing_else(self):
        flux_real = load('ql_flux', 'src/13_visual_asset_generator.py')
        engines = load('ql_engines', 'src/24_video_engines.py')
        comfy = FakeComfy()

        class Eng:
            ENGINES = engines.ENGINES
            scene_seed = staticmethod(engines.scene_seed)
        orig_prepare = engines.ENGINES['ltx_i2v'].prepare

        def capture(selfx, template, image, pos, neg, seed, params, prefix):
            comfy.engines_params = params
            return orig_prepare(selfx, template, image, pos, neg, seed, params, prefix)
        engines.ENGINES['ltx_i2v'].prepare = capture
        calls = []

        class C:
            @staticmethod
            def ensure_ready():
                calls.append('start')
                return {'server': 'http://127.0.0.1:8188', 'owned': True, 'pid': 1}

            @staticmethod
            def shutdown(info):
                calls.append('shutdown')
                return 'closed'
        try:
            mods = {'flux': FakeFlux(flux_real), 'engines': Eng, 'comfy': comfy, 'qa': load('ql_qa', 'src/25_scene_qa.py')}
            out = lab.run(scene_limit=1, mods=mods, comfy=C, monitor_cls=Monitor, out_root=self.d / 'lab',
                          free=lambda s: True)
        finally:
            engines.ENGINES['ltx_i2v'].prepare = orig_prepare
        rep = json.loads((out / 'lab_report.json').read_text())
        self.assertEqual(len(rep['jobs']), 7)
        by = {r['variant']: r for r in rep['jobs']}
        self.assertEqual(by['ltx_704x1248']['status'], 'failed')
        self.assertTrue(by['ltx_704x1248']['out_of_memory'])
        self.assertEqual(by['ltx_24fps']['params']['frames'], 121)
        self.assertEqual(by['ltx_s16']['params']['steps'], 16)
        self.assertEqual(by['flux_720x1280']['metrics']['native_size'], '720x1280')
        self.assertEqual(by['ltx_s8']['resources']['vram_peak_used_mb'], 5200)
        self.assertIn('qa_passed', by['ltx_s12']['metrics'])
        self.assertEqual(calls, ['start', 'shutdown'])
        self.assertFalse(ap.LOCK.exists())
        self.assertTrue((out / 'ratings.csv').is_file() and (out / 'summary.md').is_file())
        self.assertTrue(list(out.glob('compare_scene01.mp4')))
        self.assertFalse(rep['production_config_changed'])

    def test_recommendation_needs_ratings_and_prefers_cheaper_equal_quality(self):
        run = self.d / 'run'
        run.mkdir()
        jobs = []
        for var, secs, qa in (('ltx_s8', 40, True), ('ltx_s12', 60, True), ('ltx_s16', 80, True), ('ltx_704x1248', 90, False)):
            jobs.append({'kind': 'ltx', 'variant': var, 'scene_id': 1, 'status': 'ok', 'seconds': secs, 'file': f'{var}.mp4',
                         'resources': {'vram_peak_used_mb': 5000}, 'metrics': {'qa_passed': qa, 'sharpness_common_576x1024': 10}})
        (run / 'lab_report.json').write_text(json.dumps({'jobs': jobs}))
        self.assertEqual(lab.summarize(run)['recommendation']['ltx']['decision'], 'kanit yetersiz')
        with (run / 'ratings.csv').open('w', encoding='utf-8-sig', newline='') as s:
            w = csv.writer(s)
            w.writerow(['kind', 'variant', 'scene_id', 'file', 'realism_1_5', 'detail_1_5', 'motion_1_5', 'artifacts_1_5_high_is_clean'])
            for var, score in (('ltx_s8', 3), ('ltx_s12', 4), ('ltx_s16', 4), ('ltx_704x1248', 5)):
                w.writerow(['ltx', var, 1, 'f', score, score, score, score])
        rec = lab.summarize(run)['recommendation']['ltx']
        self.assertEqual(rec['decision'], 'ltx_s12')  # 704 has failed QA; s16 is as good but slower


@unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
class TestVisualProfiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_baseline_is_unchanged_production(self):
        asm = load('vp_asm', 'src/18_motion_assembler.py')
        import visual_profile
        cfg = json.loads((ROOT / 'config' / 'visual_profiles.json').read_text())
        self.assertEqual(cfg['active'], 'baseline_v1')  # candidate is NOT activated without a watched preview
        name, prof = asm.load_visual_profile()
        historical = ("subtitles=captions.srt:force_style='FontName=Arial,FontSize=14,Bold=1,PrimaryColour=&H00FFFFFF,"
                      "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=82'")
        self.assertEqual(asm.video_filter(prof), historical)
        self.assertEqual(visual_profile.procedural_params({'width': 576}), {'width': 576})
        _, cand = asm.load_visual_profile('cinematic_v2')
        vf = asm.video_filter(cand, 'drawtext=x')
        self.assertTrue(vf.startswith('eq=') and vf.index('subtitles=') > vf.index('vignette') and vf.endswith('drawtext=x'))
        self.assertIn('MarginR=40', vf)
        self.assertEqual(visual_profile.procedural_params({'width': 576}, 'cinematic_v2')['supersample'], 2)

    def test_export_1080_is_reported_as_upscale(self):
        asm = load('vp_asm2', 'src/18_motion_assembler.py')
        src = self.d / 'm.mp4'
        ff('-f', 'lavfi', '-i', 'testsrc2=s=720x1280:r=16', '-f', 'lavfi', '-i', 'sine=f=300', '-t', '1', '-pix_fmt',
           'yuv420p', '-c:a', 'aac', '-shortest', str(src))
        rep = asm.export_1080(src, self.d / 'm_1080.mp4')
        self.assertFalse(rep['adds_real_detail'])
        self.assertFalse(rep['uploaded'])
        self.assertEqual(lab.native_size(self.d / 'm_1080.mp4'), (1080, 1920))

    def test_procedural_quality_mode_renders_and_resets(self):
        pe = load('vp_pe', 'src/29_procedural_engine.py')
        spec = {'template': 'phase_view', 'palette': 'violet', 'params': {}}
        base = {'width': 96, 'height': 160, 'frames': 3, 'fps': 16}
        a = list(pe.render_frames(spec, base, 1))
        b = list(pe.render_frames(spec, dict(base, supersample=2, surface_detail=True), 1))
        self.assertEqual(a[0].shape, b[0].shape)
        self.assertGreater(float(abs(a[1].astype(int) - b[1].astype(int)).mean()), 0.5)
        self.assertFalse(pe.DETAIL['enabled'])
        self.assertEqual([x.tobytes() for x in pe.render_frames(spec, base, 1)], [x.tobytes() for x in a])  # baseline stable

    def test_procedural_compare_cpu(self):
        out = lab.procedural_compare('cinematic_v2', 'Space', out_root=self.d, frames=3)
        rep = json.loads((out / 'procedural_compare.json').read_text())
        self.assertGreaterEqual(len(rep['scenes']), 4)
        self.assertTrue(all((out / f"{r['topic']}_b{r['beat']}_compare.mp4").is_file() for r in rep['scenes']))

    def test_previews_and_lab_outputs_are_never_uploadable(self):
        auto = load('vp_auto', 'auto_shorts.py')
        with self.assertRaises(ValueError):
            auto.select_video(ROOT / 'outputs' / 'quality_lab' / 'x' / 'preview.mp4', self.d / 'd.json')
        v = self.d / 'v.mp4'
        ff('-f', 'lavfi', '-i', 'testsrc2=s=72x128', '-t', '1', str(v))
        import hashlib
        rep = self.d / 'r.json'
        rep.write_text(json.dumps({'video_sha256': hashlib.sha256(v.read_bytes()).hexdigest(), 'qa_passed': True,
                                   'visual_mode': 'video_clips', 'preview_loop': False, 'preview_only': True,
                                   'human_visual_approval': 'REQUIRED'}))
        d = self.d / 'd.json'
        d.write_text(json.dumps({'title': 't'}))
        saved = (auto.VIDEO, auto.DRAFT, auto.REPORT)
        auto.VIDEO, auto.DRAFT, auto.REPORT = v, d, rep
        try:
            with self.assertRaises(RuntimeError):
                auto.check_video()
        finally:
            auto.VIDEO, auto.DRAFT, auto.REPORT = saved


if __name__ == '__main__':
    unittest.main()
