"""Production reliability + hardware safety (2026-12-16): real failure causes, systemic-error classification,
pre-checks, thermal policy/cooldown, scene-level alternative methods and ComfyUI model paths."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from _helpers import ROOT, load

sys.path.insert(0, str(ROOT / 'src'))
import comfy_runtime as cr  # noqa: E402
import hw_guard  # noqa: E402
import preflight  # noqa: E402

qa = load('rel_qa', 'src/25_scene_qa.py')
engines = load('rel_engines', 'src/24_video_engines.py')
auto = load('rel_auto', 'auto_shorts.py')
HAS_FFMPEG = shutil.which('ffmpeg') is not None

THR = {'warn_c': 80.0, 'pause_c': 85.0, 'emergency_c': 90.0, 'resume_below_c': 75.0, 'pause_sustain_seconds': 30.0,
       'emergency_consecutive_samples': 2, 'cooldown_min_seconds': 120.0, 'max_pause_seconds': 1800.0}


def s(temp):
    return {'gpu_temp_c': temp}


class TestThermalPolicy(unittest.TestCase):
    def test_warn_pause_sustained_and_cooldown_hysteresis(self):
        p = hw_guard.ThermalPolicy(THR)
        self.assertEqual(p.update(s(66), 0), 'ok')
        self.assertEqual(p.update(s(81), 5), 'warn')
        self.assertEqual(p.update(s(86), 10), 'warn')      # not yet sustained
        self.assertEqual(p.update(s(84), 15), 'warn')      # dropped below: sustain timer resets
        self.assertEqual(p.update(s(86), 20), 'warn')
        self.assertEqual(p.update(s(86), 50), 'paused')    # 30 s >= 85 C
        self.assertEqual(p.update(s(78), 60), 'paused')    # below pause but above resume: still paused
        self.assertEqual(p.update(s(74), 70), 'paused')    # cooldown timer starts
        self.assertEqual(p.update(s(76), 100), 'paused')   # warmed again: timer resets
        self.assertEqual(p.update(s(74), 110), 'paused')
        self.assertEqual(p.update(s(74), 229), 'paused')
        self.assertEqual(p.update(s(74), 230), 'ok')       # 120 s continuously <= 75 C
        self.assertEqual([e['to'] for e in p.events], ['warn', 'paused', 'ok'])

    def test_emergency_needs_consecutive_samples_and_latches(self):
        p = hw_guard.ThermalPolicy(THR)
        self.assertEqual(p.update(s(91), 0), 'warn')       # single spike
        self.assertEqual(p.update(s(70), 5), 'ok')
        p.update(s(90), 10)
        self.assertEqual(p.update(s(92), 15), 'emergency')
        self.assertEqual(p.update(s(50), 20), 'emergency')  # latched until the run ends

    def test_cooldown_timeout_stops(self):
        p = hw_guard.ThermalPolicy(dict(THR, max_pause_seconds=100))
        p.update(s(86), 0)
        self.assertEqual(p.update(s(86), 30), 'paused')
        self.assertEqual(p.update(s(84), 131), 'stop')

    def test_lost_sensor_pauses_never_invents_values(self):
        p = hw_guard.ThermalPolicy(THR, {'pause_after_seconds': 60})
        self.assertEqual(p.update(None, 0), 'ok')
        self.assertEqual(p.update(None, 59), 'ok')
        self.assertEqual(p.update(None, 60), 'paused')
        self.assertIn('okunamiyor', p.reason)

    def test_manufacturer_limits_only_lower_thresholds(self):
        cfg = hw_guard.load_config()
        thr = hw_guard.effective_thresholds(cfg, {'shutdown_c': 102, 'slowdown_c': 92, 'max_operating_c': 87})
        self.assertEqual((thr['warn_c'], thr['pause_c'], thr['emergency_c'], thr['resume_below_c']), (80, 85, 87, 75))
        thr = hw_guard.effective_thresholds(cfg, {'shutdown_c': None, 'slowdown_c': 88, 'max_operating_c': None})
        self.assertEqual((thr['emergency_c'], thr['pause_c'], thr['warn_c']), (83, 81, 79))
        thr = hw_guard.effective_thresholds(cfg, {})
        self.assertEqual((thr['emergency_c'], thr['pause_c']), (90, 85))
        self.assertEqual(cfg['interval_seconds'], 5)


class TestHardwareReading(unittest.TestCase):
    def run_out(self, text, code=0):
        return lambda cmd, timeout=10: SimpleNamespace(returncode=code, stdout=text, stderr='')

    def test_nvidia_smi_parsing_and_na(self):
        sample = hw_guard.query_gpu(self.run_out('66, 98, 69.12, 69.00, 4213, 6144\n'))
        self.assertEqual(sample, {'gpu_temp_c': 66.0, 'gpu_util_percent': 98.0, 'power_w': 69.12,
                                  'power_limit_w': 69.0, 'vram_used_mib': 4213.0, 'vram_total_mib': 6144.0})
        self.assertIsNone(hw_guard.query_gpu(self.run_out('70, 3, [N/A], [N/A], 10, 6144\n'))['power_w'])
        self.assertIsNone(hw_guard.query_gpu(self.run_out('[N/A], 3, 5, 60, 10, 6144\n')))  # no temp -> no sample
        self.assertIsNone(hw_guard.query_gpu(self.run_out('', 9)))

        def missing(cmd, timeout=10):
            raise FileNotFoundError('nvidia-smi')
        self.assertIsNone(hw_guard.query_gpu(missing))
        limits = hw_guard.manufacturer_limits(self.run_out(
            '    GPU Current Temp            : 45 C\n    GPU Shutdown Temp           : 102 C\n'
            '    GPU Slowdown Temp           : 99 C\n    GPU Max Operating Temp      : N/A\n'))
        self.assertEqual((limits['shutdown_c'], limits['slowdown_c'], limits['max_operating_c']), (102.0, 99.0, None))

    def test_cpu_temperature_not_invented(self):
        out = hw_guard.cpu_temperature({'cpu': {'try_acpi_thermal_zone': True}}, self.run_out('', 1))
        self.assertIsNone(out['value_c'])
        self.assertEqual(out['status'], 'okunamadi')

    def test_check_start_hot_busy_or_no_sensor(self):
        cfg = hw_guard.load_config()
        def fake_ram():
            return {'ram_total_mb': 16384, 'ram_available_mb': 8192}
        cool = hw_guard.check_start(cfg, ram_query=fake_ram, query=lambda: {'gpu_temp_c': 50, 'gpu_util_percent': 2}, limits={},
                                    sleep=lambda x: None)
        self.assertTrue(cool['ok'])
        hot = hw_guard.check_start(cfg, ram_query=fake_ram, query=lambda: {'gpu_temp_c': 79, 'gpu_util_percent': 2}, limits={},
                                   sleep=lambda x: None)
        self.assertFalse(hot['ok'])
        busy = hw_guard.check_start(cfg, ram_query=fake_ram, query=lambda: {'gpu_temp_c': 60, 'gpu_util_percent': 97}, limits={},
                                    sleep=lambda x: None)
        self.assertIn('mesgul', busy['problems'][0])
        none = hw_guard.check_start(cfg, ram_query=fake_ram, query=lambda: None, limits={}, sleep=lambda x: None)
        self.assertIn('okunamadi', none['problems'][0])


class TestMonitorAndChildWait(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / 'thermal_state.json'

    def tearDown(self):
        self.tmp.cleanup()

    def test_monitor_publishes_state_and_fires_emergency_once(self):
        temps, fired, t = iter([60, 91, 92, 93]), [], [0.0]

        def clock():
            t[0] += 5
            return t[0]
        mon = hw_guard.Monitor(hw_guard.load_config(), query=lambda: {'gpu_temp_c': next(temps), 'vram_used_mib': 4000,
                                                                      'vram_total_mib': 6144, 'power_w': 60},
                               limits={}, clock=clock, state_path=self.state,
                               on_emergency=lambda st, why: fired.append(st))
        self.assertEqual(mon.sample_once(), 'ok')
        mon.sample_once()
        self.assertEqual(mon.sample_once(), 'emergency')
        mon.sample_once()
        self.assertEqual(fired, ['emergency'])
        self.assertEqual(hw_guard.read_state(self.state)['state'], 'emergency')
        with self.assertRaises(hw_guard.ThermalStop):
            mon.wait_until_safe(sleep=lambda x: None, log=lambda *a: None)
        summ = mon.summary()
        self.assertEqual(summ['gpu_temp_c']['max'], 93)
        self.assertEqual(summ['vram_used_mib']['max'], 4000)
        csv = mon.write_timeline(Path(self.tmp.name) / 'hw.csv').read_text()
        self.assertIn('gpu_temp_c', csv.splitlines()[0])
        mon.stop()
        self.assertEqual(hw_guard.read_state(self.state)['state'], 'inactive')

    def test_child_wait_is_noop_without_monitor_and_waits_while_paused(self):
        hw_guard.wait_if_paused(self.state)  # no state file
        hw_guard.write_state({'state': 'paused', 'reason': 'x', 'updated_epoch': 0}, self.state)
        hw_guard.wait_if_paused(self.state, clock=lambda: 1000.0)  # stale (no live monitor) -> no effect
        now = [100.0]
        seq = iter(['paused', 'paused', 'ok'])

        def sleep(x):
            now[0] += x
            hw_guard.write_state({'state': next(seq), 'reason': 'sicak', 'updated_epoch': now[0]}, self.state)
        hw_guard.write_state({'state': 'paused', 'reason': 'sicak', 'updated_epoch': 100.0}, self.state)
        hw_guard.wait_if_paused(self.state, sleep=sleep, clock=lambda: now[0], log=lambda *a: None)
        hw_guard.write_state({'state': 'emergency', 'reason': 'GPU 91 C', 'updated_epoch': now[0]}, self.state)
        with self.assertRaises(hw_guard.ThermalStop):
            hw_guard.wait_if_paused(self.state, clock=lambda: now[0])


class TestFailureDetails(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.saved = (auto.SCENE_QA_REPORT, auto.ASSET_MANIFEST)
        auto.SCENE_QA_REPORT, auto.ASSET_MANIFEST = d / 'qa.json', d / 'manifest.json'
        self.since = datetime(2020, 1, 1, tzinfo=timezone.utc)

    def tearDown(self):
        auto.SCENE_QA_REPORT, auto.ASSET_MANIFEST = self.saved
        self.tmp.cleanup()

    def test_scene_qa_cause_from_report_not_exit_code(self):
        auto.SCENE_QA_REPORT.write_text(json.dumps({'scenes': [
            {'scene_id': 1, 'status': 'passed'},
            {'scene_id': 4, 'status': 'needs_human', 'reason': '3 deneme sonrasi gecemedi: hareket yok/statik (hareket 0.215)'}]}))
        exc = auto.StepFailed(1, ['python', '25_scene_qa.py'], ['Sahne 4: needs_human'], 'logs/clips.log')
        f = auto.failure_details('clips', exc, self.since)
        self.assertEqual(f['category'], 'content')
        self.assertEqual(f['details'], ['sahne 4: needs_human - 3 deneme sonrasi gecemedi: hareket yok/statik (hareket 0.215)'])
        self.assertEqual(f['signature'], 'clips|content|static')
        self.assertEqual((f['exit_code'], f['log']), (1, 'logs/clips.log'))
        self.assertIn('cikis kodu 1', str(exc))

    def test_image_precheck_cause_from_manifest(self):
        auto.ASSET_MANIFEST.write_text(json.dumps({'items': [
            {'scene_number': 6, 'status': 'precheck_failed', 'error': 'on kontrol: ana nesne cok kucuk (alan 0.023 < 0.03)'},
            {'scene_number': 7, 'status': 'generated'}]}))
        f = auto.failure_details('images', auto.StepFailed(1, ['p', '13.py'], []), self.since)
        self.assertEqual(f['details'], ['sahne 6: precheck_failed - on kontrol: ana nesne cok kucuk (alan 0.023 < 0.03)'])
        self.assertEqual(f['signature'], 'images|content|image_precheck')

    def test_infrastructure_errors_are_systemic(self):
        for step, exc in (
                ('prepare', SystemExit('URETIM KAPISI: Whisper hizalamasi saglanamadi: RuntimeError: Whisper modeli yok: x')),
                ('images', auto.StepFailed(1, ['p', '13.py'], ['requests.exceptions.ConnectionError: Max retries exceeded'])),
                ('clips', auto.StepFailed(1, ['p', '25.py'], ['torch.OutOfMemoryError: CUDA out of memory'])),
                ('compose', auto.StepFailed(-1, ['p', '18.py'], [], timed_out=True))):
            f = auto.failure_details(step, exc, None)
            self.assertEqual(f['category'], 'systemic', (step, f))
        stale = auto.failure_details('clips', auto.StepFailed(1, ['p', '25.py'], ['Sahne 2: needs_human']),
                                     datetime(2999, 1, 1, tzinfo=timezone.utc))  # old report is not this job's
        self.assertEqual(stale['details'], ['Sahne 2: needs_human'])

    def test_runpy_keeps_tail_and_log(self):
        log = Path(self.tmp.name) / 'logs' / 'step.log'
        script = Path(self.tmp.name) / 'child.py'  # absolute path: nothing is written into src/
        script.write_text("import sys\nprint('Sahne 3: needs_human (hareket yok)')\nsys.exit(1)\n")
        saved, auto.PROGRESS = auto.PROGRESS, Path(self.tmp.name) / 'PROGRESS.json'  # never touch the real status file
        try:
            with self.assertRaises(auto.StepFailed) as c:
                auto.runpy(script, log_path=log)
        finally:
            auto.PROGRESS = saved
        self.assertEqual(json.loads((Path(self.tmp.name) / 'PROGRESS.json').read_text(encoding='utf-8'))['scene'], 3)
        self.assertEqual(c.exception.returncode, 1)
        self.assertIn('Sahne 3: needs_human (hareket yok)', c.exception.tail)
        self.assertIn('needs_human', log.read_text(encoding='utf-8'))
        self.assertIsInstance(c.exception, subprocess.CalledProcessError)


class FakeVoice:
    class KokoroTTS:
        def unavailable_reason(self, cfg):
            return None

    def __init__(self, whisper):
        self.whisper = whisper

    def resolve(self, text, env=None):
        return self.whisper if 'whisper' in str(text) else None

    def load_config(self):
        return {'engine': 'sapi', 'whisper': {'enabled': True, 'model': 'models/whisper/x.bin'}}


class TestPreflight(unittest.TestCase):
    def test_missing_whisper_and_tools_fail(self):
        with tempfile.TemporaryDirectory() as d:
            missing = Path(d) / 'ggml-base.en.bin'
            out = preflight.check_voice(voice=FakeVoice(missing))
            self.assertFalse(out[0]['ok'])
            self.assertIn('Whisper modeli yok', out[0]['detail'])
            missing.write_bytes(b'0' * 2_000_000)
            self.assertTrue(preflight.check_voice(voice=FakeVoice(missing))[0]['ok'])
        tools = preflight.check_ffmpeg(which=lambda t: None)
        self.assertEqual([r['ok'] for r in tools], [False, False])
        filt = preflight.check_ffmpeg(which=lambda t: '/x/' + t, run=lambda *a, **k: SimpleNamespace(
            stdout=' ... afir              N->N       Apply FIR.\n ... whisper           A->A       Transcribe audio.\n'))
        self.assertTrue(filt[2]['ok'])
        nofilt = preflight.check_ffmpeg(which=lambda t: '/x/' + t, run=lambda *a, **k: SimpleNamespace(stdout=' afir  N->N\n'))
        self.assertFalse(nofilt[2]['ok'])
        disk = preflight.check_disk(usage=lambda p: SimpleNamespace(free=1 * 2**30))
        self.assertFalse(disk[0]['ok'])
        mods = preflight.check_modules(('json', 'surely_not_a_module_xyz'))
        self.assertEqual([m['ok'] for m in mods], [True, False])


def fake_sig(k):
    import numpy as np
    return np.full(64, float(k * 40))


class TestSceneFallback(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.images, self.clips = d / 'images', d / 'clips'
        self.images.mkdir()
        self.clips.mkdir()
        self.report = d / 'report.json'
        self.thr = qa.load_config()['thresholds']
        self.cfg = engines.load_config()

    def tearDown(self):
        self.tmp.cleanup()

    def run_qa(self, scenes, outcome, precheck=None):
        calls = []

        def generate(scene, image, out, attempt):
            calls.append((attempt, scene.get('engine'), bool(scene.get('_fallback')), scene.get('_recovery')))
            out.write_bytes(f'clip{attempt}'.encode())
            out.with_suffix('.json').write_text(json.dumps({'attempt': attempt}))

        def analyze(clip, expected, thr, image):
            engine = calls[-1][1] if calls else 'existing'
            ok = outcome(engine)
            return {'passed': ok, 'failures': [] if ok else ['hareket yok/statik (hareket 0.215)'], 'sha256': 'x',
                    'metrics': {}, 'signature': fake_sig(len(calls))}
        rep = qa.run(scenes, self.thr, {}, 3, generate, 'k', clips_dir=self.clips, images_dir=self.images,
                     report_path=self.report, analyze=analyze, engine='ltx_i2v',
                     needs_image=lambda sc: (sc.get('engine') or 'ltx_i2v') != 'procedural', precheck=precheck,
                     recover=lambda r, a: qa.recovery_for(r, a, self.cfg),
                     fallback=lambda sc, r, st: qa.fallback_for(sc, r, st, self.cfg, 'ltx_i2v'),
                     fallback_attempts=self.cfg['fallback']['max_attempts'])
        return rep, calls

    def test_exhausted_ltx_scene_uses_camera_move_only_for_that_scene(self):
        (self.images / 'scene_01.png').write_bytes(b'png')
        rep, calls = self.run_qa([{'scene_id': 1}], lambda engine: engine == 'camera_move')
        self.assertEqual([(c[0], c[1], c[2]) for c in calls],
                         [(1, None, False), (2, None, False), (3, None, False), (4, 'camera_move', True)])
        scene = rep['scenes'][0]
        self.assertEqual((scene['status'], scene['engine']), ('passed', 'camera_move'))
        self.assertEqual(scene['fallback']['from'], 'ltx_i2v')
        self.assertEqual(scene['fallback']['stage'], 'exhausted')
        self.assertEqual(rep['thresholds'], self.thr)  # QA thresholds unchanged
        # a re-run keeps the passed alternative clip (no regeneration)
        rep2, calls2 = self.run_qa([{'scene_id': 1}], lambda engine: True)
        self.assertEqual(calls2, [])
        self.assertEqual(rep2['scenes'][0]['engine'], 'camera_move')

    def test_alternative_is_bounded_and_reports_needs_human(self):
        (self.images / 'scene_01.png').write_bytes(b'png')
        rep, calls = self.run_qa([{'scene_id': 1}], lambda engine: False)
        self.assertEqual([c[0] for c in calls], [1, 2, 3, 4, 5])
        self.assertEqual([c[3]['camera_variant'] for c in calls[3:]], [0, 1])  # different camera move each time
        self.assertEqual(rep['scenes'][0]['status'], 'needs_human')
        self.assertIn('alternatif (camera_move)', rep['scenes'][0]['reason'])

    def test_rejected_image_uses_curated_procedural_alternative(self):
        (self.images / 'scene_01.png').write_bytes(b'png')
        spec = {'template': 'star_scintillation', 'palette': 'indigo', 'params': {'y': 0.38}}
        rejected = lambda img: {'passed': False, 'failures': ['ana nesne cok kucuk (alan 0.023 < 0.03)'], 'metrics': {}}
        rep, calls = self.run_qa([{'scene_id': 1, 'fallback_procedural': spec}], lambda engine: engine == 'procedural',
                                 precheck=rejected)
        self.assertEqual([(c[0], c[1]) for c in calls], [(1, 'procedural')])
        self.assertEqual(rep['scenes'][0]['status'], 'passed')
        self.assertEqual(rep['scenes'][0]['fallback']['stage'], 'image_rejected')
        # without a curated alternative the scene still stops for a human (no generic guess)
        self.report.unlink()
        for f in self.clips.glob('*'):
            f.unlink() if f.is_file() else None
        rep, calls = self.run_qa([{'scene_id': 1}], lambda engine: True, precheck=rejected)
        self.assertEqual(calls, [])
        self.assertEqual(rep['scenes'][0]['status'], 'image_rejected')

    def test_gate_fingerprints_accept_only_configured_alternatives(self):
        plan = {'script_sha256': 'a', 'scenes': [{'scene_id': 1, 'narration_segment': 'x', 'image_prompt_en': 'p'}]}
        base = qa.expected_fingerprints(plan, self.cfg, 'ltx_i2v', self.images)
        self.report.write_text(json.dumps({'video_key': 'k', 'scenes': [
            {'scene_id': 1, 'fallback': {'scene_patch': {'engine': 'camera_move'}}}]}))
        patched = qa.expected_fingerprints(plan, self.cfg, 'ltx_i2v', self.images, self.report, 'k')
        self.assertEqual(patched[1]['engine'], 'camera_move')
        self.assertNotEqual(patched[1], base[1])
        self.assertEqual(qa.expected_fingerprints(plan, self.cfg, 'ltx_i2v', self.images, self.report, 'other')[1], base[1])
        self.report.write_text(json.dumps({'video_key': 'k', 'scenes': [
            {'scene_id': 1, 'fallback': {'scene_patch': {'engine': 'wan_i2v'}}}]}))  # not a configured alternative
        self.assertEqual(qa.expected_fingerprints(plan, self.cfg, 'ltx_i2v', self.images, self.report, 'k')[1], base[1])

    @unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
    def test_real_camera_move_and_star_render_pass_unchanged_qa(self):
        src = Path(self.tmp.name) / 'src.png'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=576x1024:d=1', '-frames:v', '1',
                        str(src)], check=True)
        params = dict(self.cfg['engines']['camera_move']['params'], frames=33)
        expected = {'seconds': 33 / 16, 'width': 576, 'height': 1024}
        cam = load('rel_cam', 'src/30_camera_motion.py')
        out = Path(self.tmp.name) / 'cam.mp4'
        info = cam.render(src, out, params, 0)
        self.assertFalse(info['adds_real_detail'])
        res = qa.analyze_clip(out, expected, self.thr, src)
        self.assertTrue(res['passed'], res['failures'])
        self.assertLess(res['metrics']['input_luma_drift'], 5)
        pe = load('rel_pe', 'src/29_procedural_engine.py')
        star = Path(self.tmp.name) / 'star.mp4'
        pe.render({'template': 'star_scintillation', 'palette': 'indigo', 'params': {'y': 0.38}}, star,
                  {'width': 576, 'height': 1024, 'frames': 33, 'fps': 16}, 3)
        res = qa.analyze_clip(star, expected, self.thr, None)
        self.assertTrue(res['passed'], res['failures'])

    def test_library_and_planner_carry_the_curated_alternative(self):
        lib = json.loads((ROOT / 'content' / 'short_scripts_library.json').read_text(encoding='utf-8'))
        beat = lib['scripts']['Twinkling Stars']['beats'][3]
        self.assertEqual(beat['visual']['fallback_procedural']['template'], 'star_scintillation')
        pe = load('rel_pe2', 'src/29_procedural_engine.py')
        pe.validate(beat['visual']['fallback_procedural'])


class FakeHTTP:
    def __init__(self, missing=True):
        self.missing = missing

    def __call__(self, url, timeout=5.0):
        if url.endswith('/system_stats'):
            return {'system': {}}
        if url.endswith('/object_info'):
            ckpt = [] if self.missing else ['ltxv-2b-0.9.6-distilled-04-25.safetensors']
            return {c: {'input': {'required': {'ckpt_name': [ckpt], 'unet_name': [[]], 'clip_name1': [[]],
                                               'clip_name2': [[]], 'vae_name': [[]], 'clip_name': [[]]}}}
                    for c in ('CheckpointLoaderSimple',)}
        return {}


class TestComfyModels(unittest.TestCase):
    def test_missing_models_fail_fast_not_full_timeout(self):
        t = [0.0]

        def sleep(x):
            t[0] += x
        cfg = {'required_workflows': ['workflows/ltx_i2v_576x1024.json'], 'poll_seconds': 5, 'models_grace_seconds': 30}
        with self.assertRaises(cr.ComfyUIError) as c:
            cr.wait_ready('http://127.0.0.1:8188', cfg, 420, get=FakeHTTP(), sleep=sleep, clock=lambda: t[0])
        self.assertIn('model', str(c.exception))
        self.assertLess(t[0], 60)

    def test_generated_extra_model_paths_for_existing_shared_folder(self):
        with tempfile.TemporaryDirectory() as d:
            models = Path(d) / 'models'
            models.mkdir()
            saved = cr.AUTO
            cr.AUTO = Path(d) / 'automation'
            try:
                found = cr.resolve_extra_paths({'mode': 'python_main', 'python': 'py', 'main_py': Path(d) / 'main.py',
                                                'extra_model_paths_config': None}, {'models_root': str(models)})
            finally:
                cr.AUTO = saved
            text = Path(found['extra_model_paths_config']).read_text()
            self.assertIn('base_path: "' + str(models).replace('\\', '/') + '"', text)
            self.assertIn('    checkpoints: checkpoints', text)
            self.assertTrue(found['extra_model_paths_generated'])
            cmd, _ = cr.launch_command(found, 'http://127.0.0.1:8188')
            self.assertIn('--extra-model-paths-config', cmd)
            keep = cr.resolve_extra_paths({'mode': 'python_main', 'extra_model_paths_config': Path('x.yaml')},
                                          {'models_root': str(models)})
            self.assertEqual(keep['extra_model_paths_config'], Path('x.yaml'))  # an existing config wins
            none = cr.resolve_extra_paths({'mode': 'python_main', 'extra_model_paths_config': None},
                                          {'models_root': str(Path(d) / 'absent')})
            self.assertIsNone(none['extra_model_paths_config'])

    def test_emergency_stop_touches_only_our_queue_items(self):
        posts = []
        queue = {'queue_running': [[1, 'ours', {'9': {'inputs': {'filename_prefix': 'autoshorts/ltx_i2v_scene_01_a1'}}}]],
                 'queue_pending': [[2, 'theirs', {'9': {'inputs': {'filename_prefix': 'ComfyUI'}}}],
                                   [3, 'ours2', {'9': {'inputs': {'filename_prefix': 'AutoShorts_FLUX_scene_02'}}}]]}
        acts = cr.emergency_stop({'server': 'http://127.0.0.1:8188', 'owned': False}, get=lambda u, t=5: queue,
                                 post=lambda u, d: posts.append((u.rsplit('/', 1)[-1], d)))
        self.assertEqual(posts, [('queue', {'delete': ['ours2']}), ('interrupt', {})])
        self.assertEqual(len(acts), 2)
        posts.clear()
        cr.emergency_stop({'server': 'http://127.0.0.1:8188', 'owned': False},
                          get=lambda u, t=5: {'queue_running': [[1, 'theirs', {}]], 'queue_pending': []},
                          post=lambda u, d: posts.append(u))
        self.assertEqual(posts, [])  # someone else's running job is never interrupted


if __name__ == '__main__':
    unittest.main()
