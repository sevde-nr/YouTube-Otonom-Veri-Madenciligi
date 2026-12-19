"""Short-format profile, audio-first duration gate, timed scene plan, asset fingerprints and stale-asset protection.

TTS and whisper are faked (real Kokoro/whisper run only on Windows); FFmpeg is real.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from _helpers import ROOT, load

script = load('sf_script', 'src/10_script_generation.py')
planner = load('sf_planner', 'src/12_scene_visual_planner.py')
voice = load('sf_voice', 'src/26_voiceover.py')
af = load('sf_audio_first', 'src/28_audio_first.py')
qa = load('sf_qa', 'src/25_scene_qa.py')
engines = load('sf_engines', 'src/24_video_engines.py')
assembler = load('sf_assembler', 'src/18_motion_assembler.py')
import asset_fingerprint as fp  # noqa: E402

HAS_FFMPEG = bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))
PROFILE_NAME, PROFILE = script.load_profile()
CLIP_SECONDS = 81 / 16


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', *map(str, args)], check=True)


class FakeTTS:
    """Writes a sine tone whose length is words * seconds_per_word (stands in for Kokoro)."""

    def __init__(self, seconds_per_word):
        self.spw = seconds_per_word
        self.calls = 0

    def unavailable_reason(self, cfg):
        return None

    def synthesize(self, text, wav, cfg):
        self.calls += 1
        ffmpeg('-f', 'lavfi', '-i', f'sine=f=220:d={len(text.split()) * self.spw:.3f}', wav)


def fake_whisper(spw, drop_every=None):
    """ASR stand-in: one segment per narration word at the same pace as FakeTTS."""
    def run(wav, model, workdir):
        words = (workdir / '_narration.txt').read_text(encoding='utf-8').split() if (workdir / '_narration.txt').is_file() else FAKE_TEXT['words']
        lines = []
        for i, w in enumerate(words):
            if drop_every and i % drop_every:
                continue
            lines.append(json.dumps({'start': int(i * spw * 1000), 'end': int((i + 0.9) * spw * 1000), 'text': w}))
        return voice.parse_whisper_jsonl('\n'.join(lines))
    return run


FAKE_TEXT = {'words': []}


def voice_cfg(font=None, speed=1.0, engine='kokoro'):
    cfg = {'engine': engine, 'fallback': [], 'kokoro': {'voice': 'af_heart', 'speed': speed, 'lang': 'en-us'},
           'whisper': {'enabled': True, 'min_recall': 0.7, 'model': 'models/whisper/ggml-base.en.bin'}}
    if font:
        cfg['overlay'] = {'enabled': True, 'fontfile': str(font), 'title_seconds': 2.0}
    return cfg


def space_draft(profile=PROFILE):
    return script.make_short_draft({'topic': 'Space', 'duration_band_seconds': '31-45'}, PROFILE_NAME, profile)


def run_produce(draft, spw, out_dir, profile=PROFILE, cfg=None, tts=None, whisper=None):
    """Patch whisper input so the fake ASR follows the CURRENT narration on every attempt."""
    original = voice.build_voice_track

    def build(d, workdir, c, e, w):
        FAKE_TEXT['words'] = d['narration'].split()
        return original(d, workdir, c, e, w)

    voice.build_voice_track = build
    try:
        return af.produce(draft, voice, script, cfg or voice_cfg(), profile, out_dir=out_dir,
                          engines={'kokoro': tts or FakeTTS(spw)}, whisper=whisper or fake_whisper(spw),
                          rate_log=Path(out_dir) / 'rates.jsonl')
    finally:
        voice.build_voice_track = original


class TestProfileAndScripts(unittest.TestCase):
    def test_profile_is_a_user_constraint(self):
        self.assertEqual(PROFILE['source'], 'user_production_constraint')
        self.assertEqual(PROFILE['hard_max_seconds'], 25.0)

    def test_every_topic_has_short_beats_and_keeps_decision_band(self):
        for topic in script.BRIEFS:
            draft = script.make_short_draft({'topic': topic, 'duration_band_seconds': '46-60'}, PROFILE_NAME, PROFILE)
            self.assertTrue(draft['audio_first'])
            self.assertEqual(draft['duration_decision']['decision_engine_band_seconds'], '46-60')
            self.assertEqual(draft['production_constraint']['source'], 'user_production_constraint')
            self.assertEqual(draft['fact_check_status'], 'NOT_VERIFIED')
            self.assertTrue(55 <= draft['narration_word_count'] <= 80, (topic, draft['narration_word_count']))
            self.assertTrue(all(b['priority'] in (1, 2, 3) and b.get('visual') for b in draft['beats']))

    def test_shortening_removes_whole_low_priority_beats_only(self):
        draft = space_draft()
        texts = [b['text'] for b in draft['beats']]
        shorter = script.shorten_draft(draft)
        self.assertEqual(len(shorter['beats']), len(texts) - 1)
        self.assertEqual(shorter['beats_removed'][-1]['priority'], 3)
        self.assertTrue(all(b['text'] in texts for b in shorter['beats']))  # sentences never cut
        while shorter is not None:
            last, shorter = shorter, script.shorten_draft(shorter)
        self.assertTrue(all(b['priority'] == 1 for b in last['beats']))

    def test_no_profile_keeps_legacy_decision_engine_behaviour(self):
        draft = script.make_draft({'topic': 'Space', 'duration_band_seconds': '31-45'})
        self.assertNotIn('audio_first', draft)
        self.assertEqual(draft['target_duration_band'], '31-45')


@unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
class TestAudioFirstGate(unittest.TestCase):
    def test_within_limit_first_try(self):
        with tempfile.TemporaryDirectory() as d:
            draft, track = run_produce(space_draft(), 0.30, Path(d))  # 69 words -> ~20.7 s
            self.assertEqual(len(track['attempts']), 1)
            self.assertLessEqual(track['duration_seconds'], 24.9)
            self.assertEqual(track['timing']['source'], 'whisper_aligned')
            self.assertEqual(draft['production_gate']['status'], 'audio_passed')
            self.assertEqual(track['fingerprint']['script_sha256'], fp.script_hash(draft))
            self.assertEqual(len((Path(d) / 'rates.jsonl').read_text().splitlines()), 1)

    def test_too_long_is_shortened_by_whole_beats_then_passes(self):
        with tempfile.TemporaryDirectory() as d:
            draft, track = run_produce(space_draft(), 0.40, Path(d))  # 69 w = 27.6 s; 58 w = 23.2 s
            self.assertEqual(len(track['attempts']), 2)
            self.assertEqual(len(draft['beats_removed']), 1)
            self.assertLessEqual(track['duration_seconds'], 24.9)
            self.assertEqual(len(list((Path(d) / 'attempts').iterdir())), 2)  # every attempt kept

    def test_failure_is_bounded_and_blocks(self):
        tts = FakeTTS(0.60)  # even essential sentences exceed 25 s
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(af.ProductionGateError) as ctx:
                run_produce(space_draft(), 0.60, Path(d), tts=tts)
            self.assertLessEqual(tts.calls, PROFILE['max_shorten_attempts'] + 1)
            self.assertLessEqual(len(ctx.exception.attempts), PROFILE['max_shorten_attempts'] + 1)

    def test_no_speedup_and_required_engine_and_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(af.ProductionGateError):
                run_produce(space_draft(), 0.30, Path(d) / 'a', cfg=voice_cfg(speed=1.2))
            with self.assertRaises(af.ProductionGateError):  # fallback voice does not meet the quality rule
                af.produce(space_draft(), voice, script, voice_cfg(engine='sapi'), PROFILE, out_dir=Path(d) / 'b',
                           engines={'sapi': FakeTTS(0.3)}, whisper=fake_whisper(0.3), rate_log=None)
            with self.assertRaises(af.ProductionGateError):  # ASR matches too few words -> no alignment
                run_produce(space_draft(), 0.30, Path(d) / 'c', whisper=fake_whisper(0.30, drop_every=2))

    def test_caption_check_detects_lost_words(self):
        with tempfile.TemporaryDirectory() as d:
            srt = Path(d) / 'c.srt'
            srt.write_text('1\n00:00:00,000 --> 00:00:01,000\nThe Moon never\n', encoding='utf-8')
            self.assertEqual(af.check_captions(srt, 'The Moon never'), [])
            self.assertTrue(af.check_captions(srt, 'The Moon never changes'))

    def test_rate_estimate_needs_several_observations(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'r.jsonl'
            log.write_text(json.dumps({'engine': 'kokoro', 'voice': 'af_heart', 'speed': 1.0, 'lang': 'en-us',
                                       'words_per_second': 3.1}) + '\n', encoding='utf-8')
            est = af.rate_estimate(log, voice_cfg(), 2.1)
            self.assertEqual((est['words_per_second'], est['source'], est['n']), (2.1, 'default_uncalibrated', 1))


@unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
class TestTimedPlan(unittest.TestCase):
    def test_scenes_follow_measured_speech_and_fit_one_clip(self):
        with tempfile.TemporaryDirectory() as d:
            draft, track = run_produce(space_draft(), 0.33, Path(d))
        plan = planner.build_timed_plan(draft, track, CLIP_SECONDS, PROFILE)
        scenes = plan['scenes']
        self.assertEqual(scenes[0]['start_seconds'], 0.0)
        self.assertAlmostEqual(scenes[-1]['end_seconds'], track['duration_seconds'], places=2)
        for a, b in zip(scenes, scenes[1:]):
            self.assertEqual(a['end_seconds'], b['start_seconds'])
            self.assertNotEqual(a['shot'], b['shot'])
        self.assertTrue(all(s['duration_seconds'] <= CLIP_SECONDS for s in scenes))
        ranges = [w for s in scenes for w in range(*s['word_range'])]
        self.assertEqual(ranges, list(range(len(track['words']))))
        for s in scenes:
            self.assertIn('lower third', s['image_prompt_en'])
            self.assertIn('No text', s['image_prompt_en'])
            self.assertIsNone(s['fallback_asset_type'])  # no static zoom fallback
        self.assertEqual(plan['script_sha256'], fp.script_hash(draft))

    def test_long_beat_is_split_into_two_scenes(self):
        with tempfile.TemporaryDirectory() as d:
            draft, track = run_produce(space_draft(), 0.36, Path(d))
            track = dict(track)
        slow = [(a * 1.6, b * 1.6) for a, b in track['word_times']]  # stretch timing -> long beats
        track.update(word_times=slow, duration_seconds=track['word_times'][-1][1] * 1.6 + 0.2)
        plan = planner.build_timed_plan(draft, track, CLIP_SECONDS, PROFILE)
        self.assertGreater(plan['number_of_scenes'], len(draft['beats']))
        self.assertTrue(any(s['continuation'] for s in plan['scenes']))


class TestFingerprints(unittest.TestCase):
    def test_same_file_name_from_another_script_is_not_reused(self):
        wf = fp.workflow_identity(ROOT / 'workflows' / 'flux_schnell_t2i.json')
        self.assertIn('flux1-schnell-Q3_K_S.gguf', wf['models'])
        scene = {'scene_id': 1, 'narration_segment': 'The Moon never changes shape.', 'image_prompt_en': 'moon'}
        old = fp.image_fingerprint({'script_sha256': 'A'}, scene, wf, 576, 1024)
        new = fp.image_fingerprint({'script_sha256': 'B'}, scene, wf, 576, 1024)
        with tempfile.TemporaryDirectory() as d:
            png, side = Path(d) / 'scene_01.png', Path(d) / 'scene_01.json'
            png.write_bytes(b'png')
            self.assertTrue(fp.check_asset(png, side, new))  # no sidecar -> legacy file is not reusable
            side.write_text(json.dumps({'fingerprint': old, 'sha256': fp.sha256_file(png)}))
            self.assertIn('script_sha256', fp.check_asset(png, side, new))
            self.assertEqual(fp.check_asset(png, side, old), [])
            self.assertTrue(fp.check_asset(png, side, fp.image_fingerprint({'script_sha256': 'A'}, scene, wf, 512, 512)))
            png.write_bytes(b'changed')
            self.assertTrue(fp.check_asset(png, side, old))
            moved = fp.supersede([png, side], Path(d) / 'superseded', 'test')
            self.assertFalse(png.exists())
            self.assertTrue(all(Path(m).is_file() for m in moved))  # moved, never deleted


def make_clip(path, hue):
    ffmpeg('-f', 'lavfi', '-i', 'testsrc2=s=576x1024:r=16', '-t', f'{CLIP_SECONDS}', '-vf', f'hue=h={hue}',
           '-pix_fmt', 'yuv420p', path)


def fake_analyze_factory():
    rng = np.random.default_rng(0)

    def analyze(clip, expected, thr, image):
        return {'passed': True, 'failures': [], 'sha256': fp.sha256_file(clip), 'metrics': {},
                'signature': rng.uniform(0, 255, (16, 9, 4)).astype(np.float32)}
    return analyze


@unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
class TestStaleClipsAndQaReports(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.cfg = engines.load_config()
        self.draft, self.track = run_produce(space_draft(), 0.30, self.d / 'voice')
        self.plan = planner.build_timed_plan(self.draft, self.track, CLIP_SECONDS, PROFILE)
        self.images, self.clips = self.d / 'images', self.d / 'clips'
        self.images.mkdir()
        self.clips.mkdir()
        wf = fp.workflow_identity(ROOT / 'workflows' / 'flux_schnell_t2i.json')
        self.check = qa.make_asset_check(self.plan, self.cfg, 'ltx_i2v')
        for s in self.plan['scenes']:
            png = self.images / f"scene_{s['scene_id']:02d}.png"
            ffmpeg('-f', 'lavfi', '-i', f"color=c=0x{20 * s['scene_id']:02x}3050:s=576x1024", '-frames:v', '1', png)
            png.with_suffix('.json').write_text(json.dumps({
                'fingerprint': fp.image_fingerprint(self.plan, s, wf, 576, 1024), 'sha256': fp.sha256_file(png)}))

    def tearDown(self):
        self.tmp.cleanup()

    def write_clip(self, scene, hue, fingerprint=None):
        clip = self.clips / f"scene_{scene['scene_id']:02d}.mp4"
        make_clip(clip, hue)
        fpr = fingerprint or self.check(scene, self.images / f"scene_{scene['scene_id']:02d}.png", clip)[1]
        clip.with_suffix('.json').write_text(json.dumps({'fingerprint': fpr, 'sha256': fp.sha256_file(clip),
                                                         'attempt': 1}))
        return clip

    def test_stale_clip_is_superseded_without_using_an_attempt_and_regenerated(self):
        scene = self.plan['scenes'][0]
        stale = dict(self.check(scene, self.images / 'scene_01.png', Path('-'))[1], script_sha256='OLD')
        self.write_clip(scene, 0, stale)
        generated = []

        def generate(sc, image, out, attempt):
            generated.append(attempt)
            self.write_clip(sc, 90)
        report = qa.run([scene], qa.load_config()['thresholds'], {}, 3, generate, 'k', clips_dir=self.clips,
                        images_dir=self.images, report_path=self.d / 'qa.json', analyze=fake_analyze_factory(),
                        engine='ltx_i2v', asset_check=self.check)
        self.assertEqual(generated, [1])
        entry = report['scenes'][0]
        self.assertEqual(entry['status'], 'passed')
        self.assertTrue(entry['superseded'] and Path(entry['superseded'][0]).is_file())
        # check-only never moves files; it reports the stale clip
        self.write_clip(scene, 0, stale)
        report = qa.run([scene], qa.load_config()['thresholds'], {}, 3, None, 'k2', clips_dir=self.clips,
                        images_dir=self.images, report_path=self.d / 'qa2.json', analyze=fake_analyze_factory(),
                        asset_check=self.check)
        self.assertEqual(report['scenes'][0]['status'], 'stale_clip')

    def test_stale_image_blocks_clip_generation(self):
        scene = self.plan['scenes'][0]
        side = self.images / 'scene_01.json'
        data = json.loads(side.read_text())
        data['fingerprint']['script_sha256'] = 'OLD'
        side.write_text(json.dumps(data))
        report = qa.run([scene], qa.load_config()['thresholds'], {}, 3, lambda *a: self.fail('no generation'), 'k',
                        clips_dir=self.clips, images_dir=self.images, report_path=self.d / 'qa.json',
                        analyze=fake_analyze_factory(), asset_check=self.check)
        self.assertEqual(report['scenes'][0]['status'], 'stale_image')

    def test_gate_rejects_foreign_report_and_mismatched_clips(self):
        for i, s in enumerate(self.plan['scenes']):
            self.write_clip(s, i * 40)
        clips = [self.clips / f"scene_{s['scene_id']:02d}.mp4" for s in self.plan['scenes']]
        report_path = self.d / 'qa.json'
        qa.run(self.plan['scenes'], qa.load_config()['thresholds'], {}, 3, None, 'KEY', clips_dir=self.clips,
               images_dir=self.images, report_path=report_path, analyze=fake_analyze_factory(),
               engine='ltx_i2v', asset_check=self.check)
        fps = qa.expected_fingerprints(self.plan, self.cfg, 'ltx_i2v', self.images)
        self.assertEqual(qa.gate(clips, report_path, 'KEY', fps), [])
        self.assertTrue(qa.gate(clips, report_path, 'OTHER', fps))  # report of another plan
        other = dict(self.plan, script_sha256='NEW')
        self.assertTrue(qa.gate(clips, report_path, 'KEY', qa.expected_fingerprints(other, self.cfg, 'ltx_i2v', self.images)))


@unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
class TestAudioFirstAssembly(unittest.TestCase):
    """compose reuses the measured voice track, uses the timed plan and enforces the final MP4 limit."""

    def test_end_to_end(self):
        fonts = sorted(Path('/usr/share/fonts').rglob('*.ttf')) if Path('/usr/share/fonts').exists() else []
        fonts += [p for p in (Path('C:/Windows/Fonts/arialbd.ttf'),) if p.is_file()]
        if not fonts:
            self.skipTest('font yok')
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cfg = voice_cfg(font=fonts[0])
            draft, track = run_produce(space_draft(), 0.30, d / 'voice', cfg=cfg)
            plan = planner.build_timed_plan(draft, track, CLIP_SECONDS, PROFILE)
            draft['scenes'] = planner.draft_scenes_from_plan(plan)
            paths = {'draft': d / 'draft.json', 'plan': d / 'plan.json', 'track': d / 'voice_track.json'}
            paths['draft'].write_text(json.dumps(draft))
            paths['plan'].write_text(json.dumps(plan))
            paths['track'].write_text(json.dumps(track, default=str))
            visual = d / 'visual_assets'
            images, clips = visual / 'images', visual / 'motion_clips'
            images.mkdir(parents=True)
            clips.mkdir()
            ecfg = engines.load_config()
            wf = fp.workflow_identity(ROOT / 'workflows' / 'flux_schnell_t2i.json')
            check = qa.make_asset_check(plan, ecfg, 'ltx_i2v')
            for s in plan['scenes']:
                n = s['scene_id']
                png = images / f'scene_{n:02d}.png'
                ffmpeg('-f', 'lavfi', '-i', 'color=c=0x405060:s=576x1024', '-frames:v', '1', png)
                png.with_suffix('.json').write_text(json.dumps(
                    {'fingerprint': fp.image_fingerprint(plan, s, wf, 576, 1024), 'sha256': fp.sha256_file(png)}))
                clip = clips / f'scene_{n:02d}.mp4'
                make_clip(clip, n * 37)
                clip.with_suffix('.json').write_text(json.dumps(
                    {'fingerprint': check(s, png, clip)[1], 'sha256': fp.sha256_file(clip), 'attempt': 1}))
            key = hashlib.sha256(paths['plan'].read_bytes()).hexdigest()[:16]
            qa.run(plan['scenes'], qa.load_config()['thresholds'], {}, 3, None, key, clips_dir=clips,
                   images_dir=images, report_path=visual / 'scene_qa_report.json', analyze=fake_analyze_factory(),
                   engine='ltx_i2v', asset_check=check)
            names = ('DRAFT', 'CLIPS', 'DEST_DIR', 'DEST', 'REPORT', 'SRT_OUTPUT', 'SCENE_QA_REPORT', 'PLAN',
                     'VOICE_TRACK', 'load_module')
            saved = {k: getattr(assembler, k) for k in names}
            real_load = assembler.load_module

            def fake_load(name, filename):
                module = real_load(name, filename)
                if filename == '26_voiceover.py':
                    module.load_config = lambda path=None: cfg
                return module
            try:
                assembler.DRAFT, assembler.CLIPS, assembler.PLAN = paths['draft'], clips, paths['plan']
                assembler.VOICE_TRACK, assembler.SCENE_QA_REPORT = paths['track'], visual / 'scene_qa_report.json'
                assembler.DEST_DIR = d / 'render'
                assembler.DEST, assembler.REPORT = d / 'render' / 'out.mp4', d / 'render' / 'report.json'
                assembler.SRT_OUTPUT = d / 'render' / 'subs.srt'
                assembler.load_module = fake_load
                report = assembler.assemble()
                self.assertTrue(report['qa_passed'], report['qa_failures'])
                self.assertTrue(report['audio_first'])
                self.assertLessEqual(report['duration_seconds'], 25.0)
                self.assertEqual(report['scene_count'], plan['number_of_scenes'])
                self.assertEqual(report['voice']['tts']['engine_used'], 'kokoro')
                # Final MP4 limit is enforced on the rendered file (ffprobe), not only on the audio.
                strict = dict(draft, production_constraint=dict(draft['production_constraint'], hard_max_seconds=15.0))
                paths['draft'].write_text(json.dumps(strict))
                report = assembler.assemble()
                self.assertFalse(report['qa_passed'])
                self.assertTrue(any('nihai MP4' in f for f in report['qa_failures']))
                paths['draft'].write_text(json.dumps(draft))
                # A QA report made for another plan version is rejected.
                paths['plan'].write_text(json.dumps(plan, indent=1))
                with self.assertRaises(RuntimeError):
                    assembler.assemble()
                paths['plan'].write_text(json.dumps(plan))
                # A changed narration file invalidates the stored voice track.
                Path(track['wav']).write_bytes(Path(track['wav']).read_bytes() + b'\0')
                with self.assertRaises(RuntimeError):
                    assembler.assemble()
            finally:
                for k, v in saved.items():
                    setattr(assembler, k, v)


if __name__ == '__main__':
    unittest.main()
