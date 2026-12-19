"""Regression tests for the P0 fixes (duration decision, QA gate, loop ban, security)."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from _helpers import ROOT, load

script = load('p0_script', 'src/10_script_generation.py')
planner = load('p0_planner', 'src/12_scene_visual_planner.py')
assembler = load('p0_assembler', 'src/18_motion_assembler.py')
auto = load('p0_auto', 'auto_shorts.py')
security = load('p0_security', 'src/security_utils.py')


class TestDurationDecision(unittest.TestCase):
    def test_every_band_and_topic_produces_a_draft(self):
        for topic in script.EXPANDED_SCENES:  # legacy long path (library topics are short-only)
            for band in ('1-15', '16-30', '31-45', '46-60'):
                draft = script.make_draft({'topic': topic, 'duration_band_seconds': band})
                self.assertEqual(draft['target_duration_band'], band)
                self.assertGreater(draft['narration_word_count'], 0)

    def test_strategy_band_is_used_when_content_fits(self):
        draft = script.make_draft({'topic': 'Technology', 'duration_band_seconds': '31-45'})
        self.assertEqual(draft['duration_decision']['reason'], 'within_strategy_band')
        self.assertTrue(31 <= draft['estimated_narration_seconds_at_2_1_wps'] <= 45)

    def test_short_band_uses_shortest_complete_content_and_reports_it(self):
        draft = script.make_draft({'topic': 'Technology', 'duration_band_seconds': '1-15'})
        self.assertEqual(draft['duration_decision']['reason'], 'content_minimum_exceeds_strategy_band')
        self.assertLess(draft['estimated_narration_seconds_at_2_1_wps'], 46)
        self.assertTrue(any('Duration decision' in w for w in draft['warnings']))

    def test_publish_time_from_strategy_is_kept(self):
        draft = script.make_draft({'topic': 'Space', 'duration_band_seconds': '16-30',
                                   'weekday_utc': 'Wednesday', 'hour_utc': 2})
        self.assertEqual(draft['suggested_publish_weekday_utc'], 'Wednesday')
        self.assertEqual(draft['suggested_publish_hour_utc'], 2)

    def test_scenes_fit_one_shot(self):
        for topic in script.EXPANDED_SCENES:  # legacy long path (library topics are short-only)
            draft = script.make_draft({'topic': topic, 'duration_band_seconds': '46-60'}, max_scene_seconds=5.0)
            for scene in draft['scenes']:
                self.assertLessEqual(scene['end_seconds'] - scene['start_seconds'], 5.0 + 0.01, (topic, scene))
            self.assertEqual(' '.join(s['on_screen_text'] for s in draft['scenes']).split(),
                             draft['narration'].split())

    def test_cli_topic_does_not_override_strategy(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            strategy = {'topic': 'Technology', 'duration_band_seconds': '31-45', 'weekday_utc': 'Monday', 'hour_utc': 5}
            (d / 'strategy.json').write_text(json.dumps(strategy), encoding='utf-8')
            saved = script.STRATEGY, script.OUT, sys.argv
            try:
                script.STRATEGY, script.OUT = d / 'strategy.json', d
                sys.argv = ['x', '--topic', 'Technology', '--no-profile']
                script.main()
                draft = json.loads((d / 'video_script_draft.json').read_text(encoding='utf-8'))
                self.assertEqual(draft['target_duration_band'], '31-45')
                self.assertEqual(draft['suggested_publish_weekday_utc'], 'Monday')
                # With the user production profile the decision-engine band is still recorded, not replaced.
                sys.argv = ['x', '--topic', 'Technology']
                script.main()
                draft = json.loads((d / 'video_script_draft.json').read_text(encoding='utf-8'))
                self.assertEqual(draft['duration_decision']['decision_engine_band_seconds'], '31-45')
                self.assertEqual(draft['duration_decision']['applied_constraint'], 'user_production_constraint')
                self.assertEqual(draft['suggested_publish_weekday_utc'], 'Monday')
                sys.argv = ['x', '--topic', 'Space']
                with self.assertRaises(SystemExit):
                    script.main()
            finally:
                script.STRATEGY, script.OUT, sys.argv = saved

    def test_plan_has_no_duplicate_visuals(self):
        for topic in script.EXPANDED_SCENES:  # legacy long path (library topics are short-only)
            plan = planner.build_plan(script.make_draft({'topic': topic, 'duration_band_seconds': '46-60'}))
            descriptions = [s['visual_description'] for s in plan['scenes']]
            self.assertEqual(len(descriptions), len(set(descriptions)), topic)


class TestLoopBan(unittest.TestCase):
    def test_plan_extension(self):
        self.assertEqual(assembler.plan_extension(5.0, 4.0)['mode'], 'trim')
        self.assertEqual(assembler.plan_extension(5.0, 5.5, 1.15)['mode'], 'slowdown')
        self.assertEqual(assembler.plan_extension(2.06, 9.4)['mode'], 'too_short')
        self.assertEqual(assembler.plan_extension(2.06, 9.4, allow_loop_preview=True)['mode'], 'ping_pong_repeat')
        with self.assertRaises(ValueError):
            assembler.plan_extension(0.1, 3)

    def test_cli_accepts_preview_flag_and_validates_slowdown(self):
        out = subprocess.run([sys.executable, str(ROOT / 'src/18_motion_assembler.py'), '--help'],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0)
        self.assertIn('--allow-loop-preview', out.stdout)
        bad = subprocess.run([sys.executable, str(ROOT / 'src/18_motion_assembler.py'), '--max-slowdown', '3'],
                             capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'ffmpeg yok')
    def test_fitted_clip_has_exact_length_without_loop(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / 'src.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc=size=576x1024:rate=16',
                            '-t', '5.0625', '-pix_fmt', 'yuv420p', str(src)], check=True)
            for need in (3.3, 5.6):
                plan = assembler.plan_extension(assembler.probe(src)['duration'], need)
                info = assembler.make_fitted_clip(src, Path(d) / f'out_{need}.mp4', need, plan)
                self.assertIn(info['extension_mode'], ('trim', 'slowdown'))
                self.assertAlmostEqual(info['output_duration'], need, delta=0.1)
                probe = assembler.probe(Path(d) / f'out_{need}.mp4')['video']
                self.assertEqual((probe['width'], probe['height']), (720, 1280))


class TestQaGate(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        d = Path(self.dir.name)
        self.video, self.draft, self.report = d / 'v.mp4', d / 's.json', d / 'r.json'
        self.video.write_bytes(b'fake mp4 bytes')
        self.draft.write_text('{}', encoding='utf-8')
        self.saved = auto.VIDEO, auto.DRAFT, auto.REPORT, auto.APPROVAL
        auto.VIDEO, auto.DRAFT, auto.REPORT = self.video, self.draft, self.report

    def tearDown(self):
        auto.VIDEO, auto.DRAFT, auto.REPORT, auto.APPROVAL = self.saved
        self.dir.cleanup()

    def write_report(self, **changes):
        report = {'video_sha256': hashlib.sha256(self.video.read_bytes()).hexdigest(), 'visual_mode': 'video_clips',
                  'preview_loop': False, 'qa_passed': True, 'qa_failures': [], 'human_visual_approval': 'REQUIRED'}
        report.update(changes)
        self.report.write_text(json.dumps(report), encoding='utf-8')

    def test_missing_report_blocks(self):
        with self.assertRaises(RuntimeError):
            auto.check_video()

    def test_valid_report_passes(self):
        self.write_report()
        self.assertTrue(auto.check_video()['qa_passed'])

    def test_loop_preview_blocks(self):
        self.write_report(preview_loop=True)
        with self.assertRaises(RuntimeError):
            auto.check_video()

    def test_failed_qa_blocks(self):
        self.write_report(qa_passed=False, qa_failures=['siyah kare'])
        with self.assertRaisesRegex(RuntimeError, 'siyah kare'):
            auto.check_video()

    def test_report_of_another_video_blocks(self):
        self.write_report(video_sha256='0' * 64)
        with self.assertRaisesRegex(RuntimeError, 'SHA256'):
            auto.check_video()

    def test_selecting_video_by_path_cannot_skip_qa(self):
        auto.select_video(self.video, self.draft)
        self.assertIsNotNone(auto.REPORT)
        with self.assertRaises(RuntimeError):
            auto.check_video()
        sidecar = self.video.with_suffix('.qa.json')
        self.report = sidecar
        self.write_report()
        auto.select_video(self.video, self.draft)
        self.assertEqual(auto.REPORT, sidecar.resolve())
        self.assertTrue(auto.check_video()['qa_passed'])


class TestSecurity(unittest.TestCase):
    def test_local_urls(self):
        for url in ('http://127.0.0.1:8188', 'http://localhost:8188/', 'http://[::1]:8188', 'http://127.0.0.2:1'):
            self.assertTrue(security.require_local_url(url, 'x').startswith('http'))
        for url in ('http://192.168.1.5:8188', 'http://0.0.0.0:8188', 'https://example.com', 'ftp://127.0.0.1',
                    'http://user:pw@127.0.0.1:8188', 'http://127.0.0.1:8188/api?x=1', '', 'http://localhost.evil.com'):
            with self.assertRaises(ValueError, msg=url):
                security.require_local_url(url, 'x')

    def test_api_key_not_accepted_on_command_line(self):
        out = subprocess.run([sys.executable, str(ROOT / 'src/07_video_snapshot_collector.py'), '--api-key', 'X', '--dry-run'],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 2)
        self.assertNotIn('X\n', out.stdout)

    def test_comfy_scripts_reject_remote_server(self):
        for script_name in ('src/17_comfy_motion_batch.py', 'src/13_visual_asset_generator.py'):
            source = (ROOT / script_name).read_text(encoding='utf-8')
            self.assertIn('require_local_url(args.server', source)


if __name__ == '__main__':
    unittest.main()
