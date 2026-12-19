"""Second-round production architecture: per-scene engine choice, procedural renderer, image pre-check,
cause-based recovery, object-focused dark-scene rule, visual-only replan and production history.

FFmpeg is real; ComfyUI/FLUX/LTX are faked (real generation runs only on Windows).
"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from _helpers import ROOT, load

script = load('pa_script', 'src/10_script_generation.py')
planner = load('pa_planner', 'src/12_scene_visual_planner.py')
qa = load('pa_qa', 'src/25_scene_qa.py')
engines = load('pa_engines', 'src/24_video_engines.py')
proc = load('pa_proc', 'src/29_procedural_engine.py')
auto = load('pa_auto', 'auto_shorts.py')
import asset_fingerprint as fp  # noqa: E402
import visual_quality as vq  # noqa: E402

HAS_FFMPEG = bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))
PROFILE_NAME, PROFILE = script.load_profile()
CLIP_SECONDS = 81 / 16
PARAMS = engines.load_config()['engines']['procedural']['params']


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', *map(str, args)], check=True)


def write_png(path, radius, value=220, bg=4):
    """576x1024 dark image with one bright disc (radius in px) in the upper part."""
    yy, xx = np.mgrid[0:1024, 0:576]
    img = np.full((1024, 576), bg, np.uint8)
    img[(xx - 288) ** 2 + (yy - 380) ** 2 < radius ** 2] = value
    rgb = np.repeat(img[..., None], 3, axis=2)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '576x1024',
                    '-i', '-', '-frames:v', '1', str(path)], input=rgb.tobytes(), check=True)


def all_procedural_specs():
    out = []
    for topic, content in script.SHORT_SCRIPTS.items():
        for i, beat in enumerate(content['beats']):
            v = beat.get('visual') or {}
            if v.get('engine') == 'procedural':
                out.append((topic, i, v['procedural']))
    return out


def timed(draft, spw=0.3):
    words = draft['narration'].split()
    return {'words': words, 'word_times': [[i * spw, (i + 0.9) * spw] for i in range(len(words))],
            'duration_seconds': round(len(words) * spw, 3), 'fingerprint': {}}


def space_draft():
    return script.make_short_draft({'topic': 'Space', 'duration_band_seconds': '31-45'}, PROFILE_NAME, PROFILE)


@unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
class TestProceduralEngine(unittest.TestCase):
    def test_every_curated_procedural_scene_passes_unchanged_qa(self):
        thr = qa.load_config()['thresholds']
        expected = {'seconds': CLIP_SECONDS, 'width': PARAMS['width'], 'height': PARAMS['height']}
        specs = all_procedural_specs()
        self.assertGreaterEqual(len(specs), 6)
        self.assertGreaterEqual(len({t for t, _, _ in specs}), 3, 'prosedurel secim tek kategoriye bagli olmamali')
        with tempfile.TemporaryDirectory() as d:
            for topic, i, spec in specs:
                out = Path(d) / f'{topic.replace(" ", "_")}_{i}.mp4'
                proc.render(spec, out, PARAMS, seed=7)
                res = qa.analyze_clip(out, expected, thr, None)
                self.assertTrue(res['passed'], f'{topic} beat {i} {spec["template"]}: {res["failures"]}')

    def test_deterministic_and_never_overwrites(self):
        spec = {'template': 'eclipse', 'palette': 'ember', 'params': {}}
        small = dict(PARAMS, frames=6)
        a = np.stack(list(proc.render_frames(spec, small, 3)))
        b = np.stack(list(proc.render_frames(spec, small, 3)))
        self.assertTrue(np.array_equal(a, b))
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'x.mp4'
            out.write_bytes(b'keep')
            r = subprocess.run([sys.executable, str(ROOT / 'src' / '29_procedural_engine.py'), '--spec',
                                json.dumps(spec), '--out', str(out), '--frames', '4'], capture_output=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertEqual(out.read_bytes(), b'keep')

    def test_phase_geometry(self):
        # full at 0 deg: lit side faces the viewer; new at 180: lit side faces away.
        self.assertGreater(proc.seen_from_centre(0.0)[2], 0.99)
        self.assertLess(proc.seen_from_centre(np.pi)[2], -0.99)
        # waxing (between new and full, 180..360): lit on the right (light x > 0)
        self.assertGreater(proc.seen_from_centre(np.radians(270))[0], 0.99)
        with self.assertRaises(ValueError):
            proc.render({'template': 'nope'}, Path('/nonexistent/x.mp4'), PARAMS)


class TestProceduralVariation(unittest.TestCase):
    def test_mirror_refused_where_it_would_flip_phases(self):
        with self.assertRaises(ValueError):
            proc.validate({'template': 'phase_view', 'params': {'mirror': True}})
        with self.assertRaises(ValueError):
            proc.validate({'template': 'orbit_top', 'params': {'mirror': True, 'inset': True}})
        proc.validate({'template': 'eclipse', 'params': {'mirror': True}})

    def test_vary_is_bounded_and_keeps_phase_handedness(self):
        base = {'template': 'phase_view', 'palette': 'violet', 'params': {'orbit_inset': True}}
        v = proc.vary(base, 1)
        proc.validate(v)
        self.assertNotIn('mirror', v['params'])
        self.assertNotEqual(v['palette'], base['palette'])
        self.assertEqual(base['palette'], 'violet')  # input untouched
        o = proc.vary({'template': 'orbit_top', 'palette': 'indigo', 'params': {'inset': True}}, 2)
        self.assertEqual(o['params']['roll_offset'], 240)
        self.assertEqual(proc.vary(base, 0), base)

    def test_duplicate_recovery_reaches_procedural_renderer(self):
        r = qa.recovery_for('sahne 3 ile neredeyse ayni (mesafe 13.86)', 2, engines.load_config())
        self.assertEqual(r['causes'], ['duplicate'])
        self.assertEqual(r['procedural_variation'], 1)

    @unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
    def test_space_procedural_scenes_are_not_near_duplicates(self):
        # Real finding (VM rehearsal with the user's plan): eclipse vs orbit scene distance was 13.9 < 15.
        thr = qa.load_config()['thresholds']
        specs = [b['visual']['procedural'] for b in script.SHORT_SCRIPTS['Space']['beats']
                 if b['visual'].get('engine') == 'procedural']
        sig = []
        with tempfile.TemporaryDirectory() as d:
            for i, spec in enumerate(specs):
                out = Path(d) / f'{i}.mp4'
                proc.render(spec, out, PARAMS, seed=11)
                sig.append(qa.gray_frames(out).mean(axis=0))
        for i in range(len(sig)):
            for j in range(i + 1, len(sig)):
                self.assertGreaterEqual(qa.signature_distance(sig[i], sig[j]), thr['duplicate_distance_min'],
                                        f'{specs[i]["template"]} ~ {specs[j]["template"]}')


class TestPerSceneEnginePlan(unittest.TestCase):
    def test_space_plan_engines_and_unchanged_prompts(self):
        draft = space_draft()
        plan = planner.build_timed_plan(draft, timed(draft), CLIP_SECONDS, PROFILE)
        engines_by_beat = {s['beat_index']: s.get('engine') for s in plan['scenes']}
        self.assertIsNone(engines_by_beat[0])  # hook stays on the default (FLUX -> LTX)
        self.assertIsNone(engines_by_beat[4])  # full moon over the sea: kept on FLUX/LTX
        for beat in (1, 2, 3, 5, 6):
            self.assertEqual(engines_by_beat[beat], 'procedural')
        for s in plan['scenes']:
            self.assertNotIn('engine', s['visual_spec'])
            self.assertNotIn('procedural', s['visual_spec'])
            if s.get('engine') == 'procedural':
                self.assertEqual(s['preferred_asset_type'], 'procedural_animation')
                self.assertIn(s['procedural']['template'], proc.TEMPLATES)
        # New moon (beat 3) ends with the Moon between Earth and the Sun (angle 180), not a solar corona.
        new_moon = next(s for s in plan['scenes'] if s['beat_index'] == 3)
        self.assertEqual(new_moon['procedural']['params']['angle_end'], 180)
        self.assertNotIn('corona', new_moon['image_prompt_en'])

    def test_continuation_variant_continues_motion(self):
        spec = {'template': 'orbit_top', 'palette': 'indigo', 'params': {'angle_start': 10, 'angle_end': 150,
                                                                         'roll_degrees': 25}}
        v = planner.procedural_variant(spec, 1)
        self.assertEqual((v['params']['angle_start'], v['params']['angle_end']), (150, 290))
        self.assertEqual(v['params']['roll_degrees'], -25)
        self.assertEqual(spec['params']['angle_start'], 10)  # original untouched

    def test_procedural_fingerprint_needs_no_image_and_tracks_spec(self):
        draft = space_draft()
        plan = planner.build_timed_plan(draft, timed(draft), CLIP_SECONDS, PROFILE)
        plan['script_sha256'] = fp.script_hash(draft)
        cfg = engines.load_config()
        check = qa.make_asset_check(plan, cfg, 'ltx_i2v')
        scene = next(s for s in plan['scenes'] if s.get('engine') == 'procedural')
        image_problems, expected, _ = check(scene, Path('/nonexistent.png'), Path('/nonexistent.mp4'))
        self.assertEqual(image_problems, [])
        self.assertIsNone(expected['input_image_sha256'])
        self.assertEqual(expected['engine'], 'procedural')
        changed = json.loads(json.dumps(scene))
        changed['procedural']['palette'] = 'teal'
        self.assertNotEqual(check(changed, Path('-'), Path('-'))[1], expected)


class TestImagePrecheckAndDarkRule(unittest.TestCase):
    @unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
    def test_precheck(self):
        with tempfile.TemporaryDirectory() as d:
            small, large = Path(d) / 'small.png', Path(d) / 'large.png'
            write_png(small, 25)
            write_png(large, 200)
            r_small, r_large = vq.image_precheck(small), vq.image_precheck(large)
            self.assertFalse(r_small['passed'])
            self.assertTrue(any('kucuk' in f for f in r_small['failures']))
            self.assertTrue(r_large['passed'], r_large['failures'])

    def base(self, **kw):
        m = {'luma_mean': 15.0, 'contrast_mean': 40.0, 'motion_mean': 0.6, 'frozen_ratio': 0.0, 'flicker_spikes': 0,
             'subject_area_min': 0.10, 'subject_luma': 190.0}
        m.update(kw)
        return m

    def test_dark_subject_rule_does_not_relax_other_checks(self):
        thr = qa.load_config()['thresholds']
        info = {'width': 576, 'height': 1024, 'duration': CLIP_SECONDS}
        exp = {'seconds': CLIP_SECONDS, 'width': 576, 'height': 1024}
        self.assertEqual(qa.evaluate(info, self.base(), exp, thr), [])
        small = qa.evaluate(info, self.base(subject_area_min=0.01), exp, thr)
        self.assertTrue(any('karanlik' in f for f in small))
        still = qa.evaluate(info, self.base(motion_mean=0.05), exp, thr)
        self.assertTrue(any('hareket' in f for f in still))
        drift = qa.evaluate(info, self.base(luma_mean=60.0, input_luma_drift=40.0), exp, thr)
        self.assertTrue(any('isik degisimi' in f for f in drift))
        # motion threshold is not lowered
        self.assertGreaterEqual(thr['motion_min'], 0.25)


def fake_signature(seed):
    return np.random.default_rng(seed).uniform(0, 255, (16, 9, 4)).astype(np.float32)


class TestRecoveryAndPrecheckInRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.images, self.clips = d / 'images', d / 'clips'
        self.images.mkdir()
        self.clips.mkdir()
        self.report = d / 'report.json'
        self.thr = qa.load_config()['thresholds']

    def tearDown(self):
        self.tmp.cleanup()

    def test_recovery_for_causes(self):
        cfg = engines.load_config()
        self.assertIsNone(qa.recovery_for('sure 1.0 sn < 4.0 sn', 2, cfg))
        r = qa.recovery_for('hareket yok/statik (hareket 0.03); donmus kare orani 0.96', 2, cfg)
        self.assertEqual(r['causes'], ['static'])
        self.assertEqual(r['params']['img_compression'], cfg['recovery']['motion_img_compression'][0])
        r3 = qa.recovery_for('hareket yok/statik', 3, cfg)
        self.assertEqual(r3['params']['img_compression'], cfg['recovery']['motion_img_compression'][1])
        dark = qa.recovery_for('cok karanlik (luma 13)', 2, cfg)
        self.assertEqual(dark['input_gamma'], cfg['recovery']['dark_input_gamma'][0])

    def test_recovery_only_after_failure_and_attempts_not_inflated(self):
        (self.images / 'scene_01.png').write_bytes(b'png')
        calls, outcomes = [], iter([False, True])

        def generate(scene, image, out, attempt):
            calls.append((attempt, scene.get('_recovery')))
            out.write_bytes(f'clip{attempt}'.encode())
            out.with_suffix('.json').write_text(json.dumps({'attempt': attempt}))  # as 24 writes it

        def analyze(clip, expected, thr, image):
            ok = next(outcomes)
            return {'passed': ok, 'failures': [] if ok else ['hareket yok/statik (hareket 0.03)'],
                    'sha256': 'x', 'metrics': {}, 'signature': fake_signature(1)}
        rep = qa.run([{'scene_id': 1}], self.thr, {}, 3, generate, 'k', clips_dir=self.clips, images_dir=self.images,
                     report_path=self.report, analyze=analyze, engine='ltx_i2v',
                     recover=lambda reason, attempt: qa.recovery_for(reason, attempt, engines.load_config()))
        self.assertEqual([c[0] for c in calls], [1, 2])
        self.assertIsNone(calls[0][1])
        self.assertEqual(calls[1][1]['causes'], ['static'])
        scene = rep['scenes'][0]
        self.assertEqual(scene['status'], 'passed')
        self.assertEqual(len(scene['recoveries']), 1)
        self.assertEqual(max(a['attempt'] for a in scene['attempts']), 2)

    def test_precheck_blocks_video_generation(self):
        (self.images / 'scene_01.png').write_bytes(b'png')
        calls = []
        rep = qa.run([{'scene_id': 1}], self.thr, {}, 3, lambda *a: calls.append(a), 'k', clips_dir=self.clips,
                     images_dir=self.images, report_path=self.report, analyze=None, engine='ltx_i2v',
                     precheck=lambda img: {'passed': False, 'failures': ['ana nesne cok kucuk'], 'metrics': {}})
        self.assertEqual(calls, [])
        self.assertEqual(rep['scenes'][0]['status'], 'image_rejected')
        self.assertFalse(rep['all_passed'])

    def test_procedural_scene_ignores_unrelated_png(self):
        (self.images / 'scene_01.png').write_bytes(b'old flux image')
        (self.clips / 'scene_01.mp4').write_bytes(b'clip')
        seen = []

        def analyze(clip, expected, thr, image):
            seen.append(image)
            return {'passed': True, 'failures': [], 'sha256': 'x', 'metrics': {}, 'signature': fake_signature(2)}
        rep = qa.run([{'scene_id': 1, 'engine': 'procedural'}], self.thr, {}, 3, None, 'k', clips_dir=self.clips,
                     images_dir=self.images, report_path=self.report, analyze=analyze, engine='ltx_i2v',
                     needs_image=lambda sc: sc.get('engine') != 'procedural',
                     precheck=lambda img: self.fail('procedural sahnede on kontrol calismamali'))
        self.assertEqual(seen, [None])
        self.assertEqual(rep['scenes'][0]['status'], 'passed')
        self.assertEqual(rep['scenes'][0]['engine'], 'procedural')


class TestReplanKeepsAudioAndGoodAssets(unittest.TestCase):
    def test_refresh_visuals(self):
        draft = space_draft()
        old = json.loads(json.dumps(draft))
        old['beats'][0]['visual'] = dict(old['beats'][0]['visual'], subject='a small crescent Moon')
        new, changed = auto.refresh_visuals(old, script.SHORT_SCRIPTS['Space']['beats'])
        self.assertEqual(changed, [0])
        self.assertEqual(fp.script_hash(new), fp.script_hash(old))
        self.assertEqual(new['narration'], old['narration'])
        bad = json.loads(json.dumps(old))
        bad['beats'][1]['text'] += ' Extra.'
        with self.assertRaises(RuntimeError):
            auto.refresh_visuals(bad, script.SHORT_SCRIPTS['Space']['beats'])

    def test_unchanged_scene_keeps_image_and_clip_fingerprints(self):
        draft = space_draft()
        old = json.loads(json.dumps(draft))
        for i in (0, 1, 3):  # older visuals on other beats
            old['beats'][i]['visual'] = {k: v for k, v in old['beats'][i]['visual'].items()
                                         if k not in ('engine', 'procedural')}
            old['beats'][i]['visual']['subject'] += ' (old)'
        track = timed(draft)
        p_old = planner.build_timed_plan(old, track, CLIP_SECONDS, PROFILE)
        new, _ = auto.refresh_visuals(old, script.SHORT_SCRIPTS['Space']['beats'])
        p_new = planner.build_timed_plan(new, track, CLIP_SECONDS, PROFILE)
        cfg = engines.load_config()
        wf = {'workflow': 'w', 'workflow_sha256': 'x', 'models': []}
        c_old, c_new = qa.make_asset_check(p_old, cfg, 'ltx_i2v'), qa.make_asset_check(p_new, cfg, 'ltx_i2v')
        for so, sn in zip(p_old['scenes'], p_new['scenes']):
            same_img = fp.image_fingerprint(p_old, so, wf, 576, 1024) == fp.image_fingerprint(p_new, sn, wf, 576, 1024)
            same_clip = c_old(so, Path('-'), Path('-'))[1] == c_new(sn, Path('-'), Path('-'))[1]
            if sn['beat_index'] == 4:  # full moon over the sea: kept
                self.assertTrue(same_img and same_clip)
            if sn['beat_index'] in (0, 1, 3):
                self.assertFalse(same_clip)


class TestProductionHistory(unittest.TestCase):
    def test_repeat_warning(self):
        with tempfile.TemporaryDirectory() as d:
            saved = auto.AUTO, auto.HISTORY
            auto.AUTO, auto.HISTORY = Path(d), Path(d) / 'production_history.jsonl'
            try:
                draft = space_draft()
                first = auto.record_history(draft)
                second = auto.record_history(draft)
            finally:
                auto.AUTO, auto.HISTORY = saved
            self.assertEqual(first['repeat_warnings'], [])
            self.assertTrue(any('Ayni senaryo' in w for w in second['repeat_warnings']))


if __name__ == '__main__':
    unittest.main()
