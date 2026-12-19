"""Scene QA + targeted regeneration, voice/subtitle timing, overlays and the assembler gate."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from _helpers import load

qa = load('t_scene_qa', 'src/25_scene_qa.py')
voice = load('t_voice', 'src/26_voiceover.py')
assembler = load('t_assembler', 'src/18_motion_assembler.py')
HAS_FFMPEG = bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))
THR = qa.load_config()['thresholds']


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', *map(str, args)], check=True)


@unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
class TestClipAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        d = Path(cls.dir.name)
        cls.clips = {n: d / f'{n}.mp4' for n in ('good', 'static', 'black', 'flicker')}
        src = 'testsrc2=s=576x1024:r=16:d=5.0625'
        ffmpeg('-f', 'lavfi', '-i', src, '-pix_fmt', 'yuv420p', cls.clips['good'])
        ffmpeg('-f', 'lavfi', '-i', 'testsrc2=s=576x1024:r=16:d=0.1', '-vf',
               'loop=loop=-1:size=1,trim=duration=5.0625', '-r', '16', '-pix_fmt', 'yuv420p', cls.clips['static'])
        ffmpeg('-f', 'lavfi', '-i', 'color=c=black:s=576x1024:r=16:d=5.0625', '-pix_fmt', 'yuv420p', cls.clips['black'])
        ffmpeg('-f', 'lavfi', '-i', src, '-vf', "eq=brightness='if(eq(mod(n,10),0),0.6,0)':eval=frame",
               '-pix_fmt', 'yuv420p', cls.clips['flicker'])
        cls.expected = {'seconds': 5.0625, 'width': 576, 'height': 1024}

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_good_clip_passes(self):
        self.assertTrue(qa.analyze_clip(self.clips['good'], self.expected, THR)['passed'])

    def test_broken_clips_fail_for_the_right_reason(self):
        cases = {'static': 'hareket yok', 'black': 'cok karanlik', 'flicker': 'titreme'}
        for name, reason in cases.items():
            res = qa.analyze_clip(self.clips[name], self.expected, THR)
            self.assertFalse(res['passed'], name)
            self.assertTrue(any(reason in f for f in res['failures']), (name, res['failures']))

    def test_wrong_resolution_and_short_clip_fail(self):
        res = qa.analyze_clip(self.clips['good'], {'seconds': 8.0, 'width': 720, 'height': 1280}, THR)
        self.assertTrue(any('cozunurluk' in f for f in res['failures']))
        self.assertTrue(any('sure' in f for f in res['failures']))


class FakeWorld:
    """Clip files hold 'good'/'bad'/'dupN'; analyze reads them, generate follows a script."""

    def __init__(self, root, plan_outputs):
        self.clips, self.images = root / 'clips', root / 'images'
        self.clips.mkdir(exist_ok=True)
        self.images.mkdir(exist_ok=True)
        self.plan_outputs = plan_outputs  # scene -> list of contents per attempt
        self.calls = []

    def image(self, n):
        (self.images / f'scene_{n:02d}.png').write_bytes(b'png')

    def generate(self, scene, image, out, attempt):
        n = scene['scene_id']
        self.calls.append((n, attempt))
        content = self.plan_outputs[n][attempt - 1]
        out.write_text(content)
        out.with_suffix('.json').write_text(json.dumps({'attempt': attempt}))

    def analyze(self, path, expected, thr, image=None):
        content = path.read_text()
        sig = np.full((4, 4), float(content[3:]) if content.startswith('dup') else hash(content) % 97 + 100.0)
        if content.startswith('sig'):
            sig = np.full((4, 4), float(content[3:]))
        ok = content != 'bad'
        return {'passed': ok, 'failures': [] if ok else ['hareket yok/statik'], 'sha256': qa.sha256(path),
                'metrics': {}, 'signature': sig}


class TestRegenerationLoop(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.report = self.root / 'report.json'

    def tearDown(self):
        self.dir.cleanup()

    def run_world(self, outputs, existing=None, generate=True, max_attempts=3, scenes=(1, 2, 3)):
        world = FakeWorld(self.root, outputs)
        for n in scenes:
            world.image(n)
        for n, content in (existing or {}).items():
            (world.clips / f'scene_{n:02d}.mp4').write_text(content)
        report = qa.run([{'scene_id': n} for n in scenes], THR, {}, max_attempts,
                        world.generate if generate else None, 'key1', clips_dir=world.clips,
                        images_dir=world.images, report_path=self.report, analyze=world.analyze)
        return world, report

    def test_only_failing_scene_is_regenerated_and_rejected_clip_is_kept(self):
        world, report = self.run_world({2: ['bad', 'bad', 'sig10']}, existing={1: 'sig200', 2: 'bad', 3: 'sig50'})
        self.assertEqual(world.calls, [(2, 2), (2, 3)])
        self.assertTrue(report['all_passed'])
        self.assertEqual(len(list((world.clips / 'rejected').glob('scene_02_a*.mp4'))), 2)
        scene2 = report['scenes'][1]
        self.assertEqual([a['passed'] for a in scene2['attempts']], [False, False, True])

    def test_attempt_cap_marks_needs_human(self):
        world, report = self.run_world({1: ['bad', 'bad', 'bad'], 2: ['sig10'], 3: ['sig90']})
        self.assertEqual([c for c in world.calls if c[0] == 1], [(1, 1), (1, 2), (1, 3)])
        self.assertEqual(report['scenes'][0]['status'], 'needs_human')
        self.assertFalse(report['all_passed'])

    def test_check_only_never_generates(self):
        world, report = self.run_world({}, existing={1: 'sig10', 2: 'bad'}, generate=False)
        self.assertEqual(world.calls, [])
        self.assertEqual([s['status'] for s in report['scenes']], ['passed', 'failed', 'missing'])
        self.assertTrue((world.clips / 'scene_02.mp4').exists())

    def test_near_duplicate_later_scene_is_regenerated(self):
        world, report = self.run_world({3: ['sig100.5', 'sig180']}, existing={1: 'sig10', 2: 'sig100'})
        self.assertEqual(world.calls, [(3, 1), (3, 2)])
        self.assertTrue(report['all_passed'])
        self.assertIn('neredeyse ayni', json.dumps(report['scenes'][2]['attempts'][0], ensure_ascii=False))

    def test_attempt_numbers_continue_across_runs_for_same_video(self):
        self.run_world({1: ['bad', 'bad', 'bad']}, max_attempts=2, scenes=(1,))
        world, report = self.run_world({1: ['bad', 'bad', 'sig5']}, max_attempts=3, scenes=(1,))
        self.assertEqual(world.calls, [(1, 3)])
        self.assertTrue(report['all_passed'])

    def test_gate_detects_changed_clip(self):
        world, _ = self.run_world({}, existing={1: 'sig10'}, generate=False, scenes=(1,))
        clip = world.clips / 'scene_01.mp4'
        self.assertEqual(qa.gate([clip], self.report), [])
        clip.write_text('sig11')
        self.assertTrue(qa.gate([clip], self.report))
        self.assertTrue(qa.gate([clip], self.root / 'missing.json'))


class TestVoiceTiming(unittest.TestCase):
    def test_whisper_jsonl_merges_zero_length(self):
        segs = voice.parse_whisper_jsonl('{"start":0,"end":1000,"text":"where you"}\n'
                                         '{"start":1000,"end":1000,"text":"are?"}\nnot json\n'
                                         '{"start":1200,"end":2000,"text":"GPS"}')
        self.assertEqual([s['words'] for s in segs], [['where', 'you', 'are?'], ['GPS']])

    def test_alignment_interpolates_unmatched_words(self):
        script = 'The answer begins high above your head'.split()
        asr = [('The', 0.0, 0.2), ('answer', 0.2, 0.6), ('begins', 0.6, 1.0), ('above', 1.4, 1.8),
               ('your', 1.8, 2.0), ('head', 2.0, 2.4)]
        times, recall = voice.align(script, asr, 3.0)
        self.assertAlmostEqual(recall, 6 / 7)
        self.assertTrue(1.0 <= times[3][0] < times[4][0])
        self.assertEqual(times[0], (0.0, 0.2))

    def test_srt_and_scene_spans_follow_speech(self):
        words = 'One two three. Four five six seven.'.split()
        times = [(i * 0.5, i * 0.5 + 0.4) for i in range(len(words))]
        with tempfile.TemporaryDirectory() as d:
            n = voice.write_srt(Path(d) / 'c.srt', words, times, 4.0)
            text = (Path(d) / 'c.srt').read_text()
        self.assertEqual(n, 2)
        self.assertIn('00:00:01,500 --> ', text)
        self.assertEqual(voice.scene_spans([3, 4], times, 4.0), [(0.0, 1.5), (1.5, 4.0)])
        with self.assertRaises(ValueError):
            voice.scene_spans([3, 3], times, 4.0)

    def test_tts_fallback_is_reported_and_total_failure_raises(self):
        class Missing:
            def unavailable_reason(self, cfg):
                return 'kurulu degil'

        class Works:
            def unavailable_reason(self, cfg):
                return None

            def synthesize(self, text, wav, cfg):
                wav.write_bytes(b'RIFF')

        cfg = {'engine': 'kokoro', 'fallback': ['sapi']}
        with tempfile.TemporaryDirectory() as d:
            res = voice.synthesize('hello', Path(d) / 'a.wav', cfg, {'kokoro': Missing(), 'sapi': Works()})
            self.assertEqual((res['engine_used'], res['fallback_used']), ('sapi', True))
            with self.assertRaises(RuntimeError):
                voice.synthesize('hello', Path(d) / 'b.wav', cfg, {'kokoro': Missing(), 'sapi': Missing()})

    def test_overlay_text_limits(self):
        self.assertEqual(voice.wrap('How Does GPS Find You?'), 'How Does GPS\nFind You?')
        with self.assertRaises(ValueError):
            voice.wrap('This label is far too long to be a readable short overlay on a phone')
        cfg = {'overlay': {'enabled': True, 'title_seconds': 2.5, 'max_label_chars': 10}}
        with self.assertRaises(ValueError):
            voice.plan_overlays({'title': 'T', 'scenes': [{'overlay_text': 'way too long label'}]}, [(0, 3)], cfg)
        items = voice.plan_overlays({'title': 'T', 'scenes': [{'overlay_text': 'Short'}, {}]}, [(0, 2), (2, 5)], cfg)
        self.assertEqual([i['kind'] for i in items], ['title'])


@unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
class TestVoiceTestCommand(unittest.TestCase):
    """voice-test: standalone TTS + alignment report; refuses to overwrite a non-empty directory."""

    def test_report_and_no_overwrite(self):
        class FakeTTS:
            def unavailable_reason(self, cfg):
                return None

            def synthesize(self, text, wav, cfg):
                ffmpeg('-f', 'lavfi', '-i', 'sine=f=200:d=9', wav)

        cfg = {'engine': 'sapi', 'fallback': [], 'whisper': {'enabled': True, 'min_recall': 0.7}}
        fake_whisper = lambda wav, model, wd: voice.parse_whisper_jsonl(  # noqa: E731
            '{"start":0,"end":3800,"text":"Your phone hears satellites."}\n'
            '{"start":4200,"end":8600,"text":"It measures timing."}')
        draft = {'narration': 'Your phone hears satellites. It measures timing.',
                 'scenes': [{'on_screen_text': 'Your phone hears satellites.'},
                            {'on_screen_text': 'It measures timing.'}]}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / 'draft.json').write_text(json.dumps(draft), encoding='utf-8')
            out = d / 'vt'
            rep = voice.voice_test(d / 'draft.json', out, cfg, {'sapi': FakeTTS()}, fake_whisper)
            self.assertEqual(rep['timing']['source'], 'whisper_aligned')
            self.assertEqual(rep['scene_count'], 2)
            self.assertEqual(len(rep['scene_spans']), 2)
            self.assertAlmostEqual(rep['duration_seconds'], 9.0, delta=0.1)
            self.assertTrue((out / 'voice_test_report.json').is_file())
            self.assertTrue((out / 'captions.srt').is_file())
            with self.assertRaises(FileExistsError):
                voice.voice_test(d / 'draft.json', out, cfg, {'sapi': FakeTTS()}, fake_whisper)


@unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
class TestAssemblerEndToEnd(unittest.TestCase):
    """Real FFmpeg render with synthetic clips; TTS and whisper are faked (no Windows/model here)."""

    def test_assemble_with_gate_voice_and_overlays(self):
        fonts = [p for p in (Path('C:/Windows/Fonts/arialbd.ttf'), Path('C:/Windows/Fonts/arial.ttf')) if p.is_file()]
        if not fonts and Path('/usr/share/fonts').exists():
            fonts = sorted(Path('/usr/share/fonts').rglob('*.ttf'))
        if not fonts:
            self.skipTest('font yok')
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            clips = d / 'clips'
            clips.mkdir()
            for n, pattern in ((1, 'testsrc2'), (2, 'mandelbrot')):
                ffmpeg('-f', 'lavfi', '-i', f'{pattern}=s=576x1024:r=16', '-t', '5.0625', '-pix_fmt', 'yuv420p',
                       clips / f'scene_{n:02d}.mp4')
            draft = {'title': 'How Does GPS Work?', 'narration': 'Your phone hears satellites. It measures timing.',
                     'scenes': [{'on_screen_text': 'Your phone hears satellites.'},
                                {'on_screen_text': 'It measures timing.', 'overlay_text': 'Timing = distance'}]}
            (d / 'draft.json').write_text(json.dumps(draft))
            saved = {k: getattr(assembler, k) for k in ('DRAFT', 'CLIPS', 'DEST_DIR', 'DEST', 'REPORT',
                                                         'SRT_OUTPUT', 'SCENE_QA_REPORT', 'load_module')}
            real_load = assembler.load_module

            class FakeTTS:
                def unavailable_reason(self, cfg):
                    return None

                def synthesize(self, text, wav, cfg):
                    ffmpeg('-f', 'lavfi', '-i', 'sine=f=200:d=9', wav)

            def fake_load(name, filename):
                module = real_load(name, filename)
                if filename == '26_voiceover.py':
                    module.load_config = lambda path=None: {
                        'engine': 'sapi', 'fallback': [], 'whisper': {'enabled': True, 'min_recall': 0.7},
                        'overlay': {'enabled': True, 'fontfile': str(fonts[0]), 'title_seconds': 2.0}}
                    module.ENGINES = {'sapi': FakeTTS}
                    original = module.build_voice_track
                    module.build_voice_track = lambda draft, temp, cfg: original(
                        draft, temp, cfg, engines={'sapi': FakeTTS()},
                        whisper=lambda wav, model, wd: voice.parse_whisper_jsonl(
                            '{"start":0,"end":3800,"text":"Your phone hears satellites."}\n'
                            '{"start":4200,"end":8600,"text":"It measures timing."}'))
                return module

            try:
                assembler.DRAFT, assembler.CLIPS = d / 'draft.json', clips
                assembler.DEST_DIR = d / 'render'
                assembler.DEST, assembler.REPORT = d / 'render' / 'out.mp4', d / 'render' / 'report.json'
                assembler.SRT_OUTPUT = d / 'render' / 'subs.srt'
                assembler.SCENE_QA_REPORT = d / 'scene_qa.json'
                assembler.load_module = fake_load
                with self.assertRaises(RuntimeError):  # no scene QA report -> blocked
                    assembler.assemble()
                qa.run([{'scene_id': 1}, {'scene_id': 2}], THR, {'seconds': 5.0, 'width': 576, 'height': 1024}, 3,
                       None, 'k', clips_dir=clips, images_dir=d, report_path=d / 'scene_qa.json')
                report = assembler.assemble()
            finally:
                for k, v in saved.items():
                    setattr(assembler, k, v)
            self.assertTrue(report['qa_passed'], report['qa_failures'])
            self.assertEqual(report['voice']['timing']['source'], 'whisper_aligned')
            self.assertEqual([o['kind'] for o in report['overlays']], ['title', 'label'])
            self.assertEqual(report['scene_qa_problems'], [])
            self.assertAlmostEqual(report['duration_seconds'], 9.0, delta=0.3)
            self.assertEqual([round(s['target_duration'], 1) for s in report['scenes']], [4.2, 4.8])


if __name__ == '__main__':
    unittest.main()
