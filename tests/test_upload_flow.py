"""Private upload integration: validation, metadata, resumable retries, test mode, duplicate and channel guards,
reconciliation, public gate, token storage, orchestration, estimates and voice comparison.

YouTube API is faked (no network); FFmpeg is real. The real upload runs only on Windows with user consent.
"""
import functools
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from _helpers import ROOT, load

auto = load('uf_auto', 'auto_shorts.py')
uploader = load('uf_uploader', 'src/14_youtube_uploader.py')
publish = load('uf_publish', 'src/19_publish_approved.py')
engines = load('uf_engines', 'src/24_video_engines.py')
voice = load('uf_voice', 'src/26_voiceover.py')
import oauth_store  # noqa: E402

HAS_FFMPEG = bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))
CHANNEL = 'UCtestchannel000000000000'


def make_mp4(path, seconds=10.0, size='720x1280'):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', f'testsrc2=s={size}:r=24', '-f', 'lavfi',
                    '-i', 'sine=f=300', '-t', str(seconds), '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest',
                    str(path)], check=True)


class Exec:
    def __init__(self, value):
        self.value = value

    def execute(self, num_retries=0):
        return self.value


class FakeHttpError(Exception):
    def __init__(self, status):
        super().__init__(f'HTTP {status}')
        self.resp = type('R', (), {'status': status})()


class FakeInsert:
    def __init__(self, yt, body, failures):
        self.yt, self.body, self.failures = yt, body, list(failures)

    def next_chunk(self, num_retries=0):
        if self.failures:
            raise FakeHttpError(self.failures.pop(0))
        vid = f'vid{len(self.yt.videos_store) + 1}'
        self.yt.videos_store[vid] = {'id': vid, 'snippet': dict(self.body['snippet'], channelId=self.yt.channel,
                                                               publishedAt=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')),
                                     'status': dict(self.body['status']), 'processingDetails': {'processingStatus': 'processing'}}
        return None, self.yt.videos_store[vid]


class FakeYT:
    def __init__(self, channel=CHANNEL, failures=(), existing_titles=()):
        self.channel, self.failures = channel, failures
        self.videos_store = {}
        self.inserts = []
        for i, t in enumerate(existing_titles):
            self.videos_store[f'old{i}'] = {'id': f'old{i}', 'snippet': {'title': t, 'channelId': channel,
                                                                     'publishedAt': '2026-12-01T00:00:00Z'},
                                         'status': {'privacyStatus': 'private'}}

    def channels(self):
        yt = self

        class C:
            def list(self, **kw):
                return Exec({'items': [{'id': yt.channel, 'snippet': {'title': 'Test Kanal'},
                                        'contentDetails': {'relatedPlaylists': {'uploads': 'UU1'}}}]})
        return C()

    def playlistItems(self):
        yt = self

        class P:
            def list(self, **kw):
                items = [{'contentDetails': {'videoId': v['id']},
                          'snippet': {'title': v['snippet']['title'], 'publishedAt': v['snippet']['publishedAt']}}
                         for v in reversed(list(yt.videos_store.values()))]
                return Exec({'items': items[:kw.get('maxResults', 50)]})
        return P()

    def videos(self):
        yt = self

        class V:
            def insert(self, part, body, media_body):
                yt.inserts.append(body)
                return FakeInsert(yt, body, yt.failures)

            def list(self, part, id):
                return Exec({'items': [yt.videos_store[i] for i in id.split(',') if i in yt.videos_store]})
        return V()


def fake_media(*a, **k):
    return object()


@unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
class UploadEnv(unittest.TestCase):
    """Temporary project outputs; module globals of auto_shorts/14 point there."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.video = d / 'shorts_draft.mp4'
        make_mp4(self.video)
        self.draft = d / 'draft.json'
        self.draft.write_text(json.dumps({
            'title': 'Why does the Moon have phases?', 'topic': 'Space', 'narration': 'a b c', 'audio_first': True,
            'production_gate': {'status': 'audio_passed'}, 'production_constraint': {'hard_max_seconds': 25.0},
            'fact_check_status': 'NOT_VERIFIED', 'decision': {'decision_type': 'manual_override'},
            'metadata': {'description': 'Why does the Moon have phases? A short explainer.',
                         'hashtags': ['#Shorts', '#Education', '#Space']}}))
        self.report = d / 'motion_render_report.json'
        self.report.write_text(json.dumps({
            'video_sha256': hashlib.sha256(self.video.read_bytes()).hexdigest(), 'qa_passed': True,
            'visual_mode': 'video_clips', 'preview_loop': False, 'human_visual_approval': 'REQUIRED',
            'duration_seconds': 10.0, 'resolution': '720x1280', 'audio_present': True}))
        self.auto_dir = d / 'automation'
        self.saved = {k: getattr(auto, k) for k in ('VIDEO', 'DRAFT', 'REPORT', 'AUTO', 'UPLOAD_INDEX', 'APPROVAL', 'load')}
        self.saved_out = uploader.OUT
        auto.VIDEO, auto.DRAFT, auto.REPORT = self.video, self.draft, self.report
        auto.AUTO, auto.UPLOAD_INDEX = self.auto_dir, self.auto_dir / 'uploads_index.json'
        auto.APPROVAL = self.auto_dir / 'approval.json'
        uploader.OUT = d / 'youtube_upload'
        self.snapshots = []
        real_load = self.saved['load']
        up = uploader
        up_upload = functools.partial(uploader.upload.__wrapped__ if hasattr(uploader.upload, '__wrapped__') else uploader.upload,
                                      media_factory=fake_media, sleep=lambda s: None)
        test = self

        def fake_load(name, filename):
            if filename == '14_youtube_uploader.py':
                class Proxy:
                    def __getattr__(self, item):
                        return up_upload if item == 'upload' else getattr(up, item)
                return Proxy()
            if filename == '15_youtube_channel.py':
                return type('S', (), {'snapshot_ids': staticmethod(lambda yt, ch, ids: test.snapshots.append(ids))})
            return real_load(name, filename)
        auto.load = fake_load

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(auto, k, v)
        uploader.OUT = self.saved_out
        self.tmp.cleanup()

    def ask(self, prompt):
        return 'PRIVATE TEST ' + hashlib.sha256(self.video.read_bytes()).hexdigest()[:8]


class TestValidation(UploadEnv):
    def test_metadata_from_chain_and_checks(self):
        qa = json.loads(self.report.read_text())
        v = uploader.validate(self.video, self.draft, qa)
        self.assertEqual(v['category_id'], '28')  # Space -> Science & Technology (policy)
        self.assertIn('Space', v['tags'])
        self.assertIn('#Shorts', v['description'])
        body = uploader.request_body(v)
        self.assertEqual(body['status']['privacyStatus'], 'private')
        self.assertTrue(body['status']['containsSyntheticMedia'])
        with self.assertRaises(RuntimeError):
            uploader.validate(self.video, self.draft, dict(qa, resolution='1080x1920'))
        with self.assertRaises(RuntimeError):
            uploader.validate(self.video, self.draft, dict(qa, duration_seconds=12.0))
        d = json.loads(self.draft.read_text())
        d['production_constraint']['hard_max_seconds'] = 9.0
        self.draft.write_text(json.dumps(d))
        with self.assertRaises(RuntimeError):
            uploader.validate(self.video, self.draft, qa)


class TestResumable(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = uploader.OUT
        uploader.OUT = Path(self.tmp.name)

    def tearDown(self):
        uploader.OUT = self.saved
        self.tmp.cleanup()

    def test_transient_retry_then_success_and_4xx_stops(self):
        yt = FakeYT(failures=[503, 500])
        req = yt.videos().insert('snippet,status', {'snippet': {'title': 't'}, 'status': {}}, None)
        sleeps = []
        resp = uploader.resumable_upload(req, max_errors=5, sleep=sleeps.append, progress=None)
        self.assertEqual(resp['id'], 'vid1')
        self.assertEqual(sleeps, [2, 4])
        req = FakeYT(failures=[403]).videos().insert('x', {'snippet': {}, 'status': {}}, None)
        with self.assertRaises(FakeHttpError):
            uploader.resumable_upload(req, sleep=lambda s: None, progress=None)
        req = FakeYT(failures=[503] * 4).videos().insert('x', {'snippet': {}, 'status': {}}, None)
        with self.assertRaises(RuntimeError):
            uploader.resumable_upload(req, max_errors=2, sleep=lambda s: None, progress=None)


class TestIntegrationTestUpload(UploadEnv):
    def test_single_private_test_upload_recorded_and_not_repeatable(self):
        yt = FakeYT()
        out = auto.upload_private(True, integration_test=True, channel_id=CHANNEL, ask=self.ask, yt=yt)
        self.assertEqual(yt.inserts[0]['status']['privacyStatus'], 'private')
        self.assertEqual(out['mode'], 'private_integration_test')
        self.assertEqual(out['fact_check_status'], 'NOT_VERIFIED')
        self.assertFalse(out['public_allowed'])
        self.assertTrue(out['api_verification']['verified'])
        index = json.loads(auto.UPLOAD_INDEX.read_text())
        self.assertIn(hashlib.sha256(self.video.read_bytes()).hexdigest(), index)
        self.assertFalse((self.auto_dir / 'upload_pending.json').exists())
        self.assertEqual(self.snapshots, [[out['video_id']]])
        with self.assertRaises(RuntimeError):  # quota of 1 test upload used / same SHA
            auto.upload_private(True, integration_test=True, channel_id=CHANNEL, ask=self.ask, yt=yt)
        self.assertEqual(len(yt.inserts), 1)
        # the record can never become public
        with self.assertRaises(RuntimeError):
            publish.public_allowed(out, {'public_publish': {'enabled': True, 'requires_fact_check_verified': True}})

    def test_guards(self):
        with self.assertRaises(RuntimeError):  # wrong OAuth channel
            auto.upload_private(True, integration_test=True, channel_id=CHANNEL, ask=self.ask, yt=FakeYT('UCother'))
        with self.assertRaises(RuntimeError):  # same title already on the channel
            auto.upload_private(True, integration_test=True, channel_id=CHANNEL, ask=self.ask,
                                yt=FakeYT(existing_titles=['Why does the Moon have phases?']))
        with self.assertRaises(RuntimeError):  # typed confirmation missing
            auto.upload_private(True, integration_test=True, channel_id=CHANNEL, ask=lambda p: 'evet', yt=FakeYT())
        with self.assertRaises(RuntimeError):  # without --confirm-upload
            auto.upload_private(False, integration_test=True, channel_id=CHANNEL, ask=self.ask, yt=FakeYT())
        rep = json.loads(self.report.read_text())
        self.report.write_text(json.dumps(dict(rep, qa_passed=False, qa_failures=['x'])))
        with self.assertRaises(RuntimeError):  # failed QA never uploads
            auto.upload_private(True, integration_test=True, channel_id=CHANNEL, ask=self.ask, yt=FakeYT())
        self.report.write_text(json.dumps(dict(rep, video_sha256='0' * 64)))
        with self.assertRaises(RuntimeError):  # report of another file
            auto.upload_private(True, integration_test=True, channel_id=CHANNEL, ask=self.ask, yt=FakeYT())
        with self.assertRaises(RuntimeError):  # normal mode still needs human approval
            auto.upload_private(True, ask=self.ask, yt=FakeYT())
        self.assertFalse(auto.UPLOAD_INDEX.exists())

    def test_reconcile_finds_interrupted_upload(self):
        yt = FakeYT()
        self.auto_dir.mkdir(parents=True)
        started = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
        (self.auto_dir / 'upload_pending.json').write_text(json.dumps(
            {'video_sha256': 'abc', 'channel_id': CHANNEL, 'title': 'Why does the Moon have phases?',
             'mode': 'private_integration_test', 'started_at': started}))
        yt.videos().insert('x', {'snippet': {'title': 'Why does the Moon have phases?'},
                                 'status': {'privacyStatus': 'private'}}, None).next_chunk()
        self.assertEqual(auto.upload_reconcile(yt), 'found')
        self.assertEqual(json.loads(auto.UPLOAD_INDEX.read_text())['abc']['video_id'], 'vid1')
        self.assertFalse((self.auto_dir / 'upload_pending.json').exists())
        self.assertTrue(list(self.auto_dir.glob('upload_pending_resolved_*.json')))

    def test_autonomous_upload_respects_stop_file(self):
        import autopilot as ap
        saved = ap.STOP
        ap.STOP = self.auto_dir / 'STOP'
        try:
            self.auto_dir.mkdir(parents=True, exist_ok=True)
            ap.STOP.write_text('x')
            self.assertEqual(auto.autonomous_upload(yt=FakeYT()), 'skipped_policy')
        finally:
            ap.STOP = saved


class TestPublicGate(unittest.TestCase):
    def test_public_requires_policy_and_verified(self):
        rec = {'mode': 'approved_private', 'fact_check_status': 'VERIFIED'}
        with self.assertRaises(RuntimeError):
            publish.public_allowed(rec, {'public_publish': {'enabled': False}})
        with self.assertRaises(RuntimeError):
            publish.public_allowed(dict(rec, fact_check_status='NOT_VERIFIED'), {'public_publish': {'enabled': True}})
        self.assertTrue(publish.public_allowed(rec, {'public_publish': {'enabled': True}}))
        policy = json.loads((ROOT / 'config' / 'upload_policy.json').read_text())
        self.assertFalse(policy['public_publish']['enabled'])
        a = policy['autonomous_private_upload']  # user authorization 2026-12-16: PRIVATE only, bounded window
        self.assertEqual((a['privacy'], a['window_end']), ('private', '2026-12-20T23:59:00+03:00'))
        self.assertEqual(a['expected_channel_id'], 'UC6RS-C0AV4bE5b1gmdD5loA')
        self.assertEqual(policy['private_integration_test']['max_uploads'], 1)


class TestOAuthStore(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'secrets' / 'youtube_oauth_token.json'
            where = oauth_store.save(path, '{"refresh_token": "x"}')
            self.assertEqual(oauth_store.load(path), '{"refresh_token": "x"}')
            if oauth_store.uses_dpapi():
                self.assertEqual(where.suffix, '.dpapi')
                self.assertNotIn(b'refresh_token', where.read_bytes())  # encrypted at rest
            else:
                self.assertEqual(os.stat(where).st_mode & 0o777, 0o600)

    def test_secrets_never_tracked_or_indexed(self):
        gi = (ROOT / '.gitignore').read_text()
        cbm = (ROOT / '.cbmignore').read_text()
        for pattern in ('secrets/', '*token*.json', '*.dpapi'):
            self.assertIn(pattern, gi)
        self.assertIn('secrets/', cbm)


class TestOrchestration(unittest.TestCase):
    def test_run_stops_at_first_failure_and_logs(self):
        with tempfile.TemporaryDirectory() as d:
            saved = auto.AUTO, auto.prepare
            auto.AUTO = Path(d)

            def boom(*a, **k):
                raise RuntimeError('URETIM KAPISI')
            auto.prepare = boom
            try:
                with self.assertRaises(RuntimeError):
                    auto.run_all('Space')
            finally:
                auto.AUTO, auto.prepare = saved
            log = json.loads(next(Path(d, 'runs').glob('run_*.json')).read_text())
            self.assertEqual([s['step'] for s in log['steps']], ['prepare'])
            self.assertEqual(log['steps'][0]['status'], 'failed')


class TestEstimates(unittest.TestCase):
    def test_estimate_uses_measured_per_engine(self):
        cfg = engines.load_config()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / 'rejected').mkdir()
            for i, (eng, sec) in enumerate([('ltx_i2v', 33.0), ('ltx_i2v', 30.0), ('ltx_i2v', 40.0), ('procedural', 10.0)]):
                (d / ('rejected' if i == 2 else '.') / f's{i}.json').write_text(json.dumps({'engine': eng, 'generation_seconds': sec}))
            est = engines.estimate_plan(cfg, [{'scene_id': 1}, {'scene_id': 2, 'engine': 'procedural'}], 'ltx_i2v', d)
            rows = {r['engine']: r for r in est['by_engine']}
            self.assertEqual(est['kind'], 'ESTIMATE')
            self.assertEqual(rows['ltx_i2v']['seconds_per_clip'], 33.0)
            self.assertIn('olculen', rows['ltx_i2v']['source'])
            self.assertEqual(rows['procedural']['seconds_per_clip'], 10.0)
            empty = engines.estimate_plan(cfg, [{'scene_id': 1}], 'ltx_i2v', Path(d) / 'none')
            self.assertIn('eski deney', empty['by_engine'][0]['source'])


@unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
class TestVoiceCompare(unittest.TestCase):
    def test_compare_writes_separate_wavs_and_metrics(self):
        class Tone:
            def unavailable_reason(self, cfg):
                return None

            def synthesize(self, text, wav, cfg):
                f = 300 if cfg['kokoro']['voice'].startswith('a') else 180
                subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', f'sine=f={f}:d=2', '-af',
                                'apad=pad_dur=0.5', '-t', '2.5', str(wav)], check=True)

        def whisper(wav, model, workdir):
            words = 'one two three'.split()
            return voice.parse_whisper_jsonl('\n'.join(json.dumps({'start': i * 600, 'end': i * 600 + 500, 'text': w})
                                                         for i, w in enumerate(words)))
        with tempfile.TemporaryDirectory() as d:
            draft = Path(d) / 'draft.json'
            draft.write_text(json.dumps({'narration': 'one two three', 'scenes': [],
                                         'production_constraint': {'hard_max_seconds': 25.0, 'audio_safety_margin': 0.1}}))
            cfg = {'engine': 'kokoro', 'fallback': ['sapi'], 'kokoro': {'voice': 'af_heart', 'speed': 1.0},
                   'whisper': {'enabled': True, 'min_recall': 0.7}}
            rep = voice.voice_compare(draft, ['af_heart', 'am_michael', 'zz_missing'], Path(d) / 'cmp', cfg,
                                      engines={'kokoro': Tone(), 'sapi': None}, whisper=whisper,
                                      available=['af_heart', 'am_michael'])
            rows = {r['voice']: r for r in rep['voices']}
            self.assertEqual(rows['zz_missing']['status'][:5], 'kurul')
            for v in ('af_heart', 'am_michael'):
                self.assertEqual(rows[v]['status'], 'ok')
                self.assertTrue(Path(rows[v]['wav']).is_file())
                self.assertTrue(rows[v]['fits_limit'])
                self.assertEqual(rows[v]['whisper_source'], 'whisper_aligned')
            self.assertEqual(rows['am_michael']['gender'], 'erkek')
            self.assertGreaterEqual(rows['af_heart']['pause_count'], 1)
            self.assertNotEqual(rows['af_heart']['wav'], rows['am_michael']['wav'])
            # female / male listening folders, light mastering measured (duration unchanged, no speed-up)
            self.assertTrue((Path(d) / 'cmp' / 'kadin' / 'af_heart.wav').is_file())
            self.assertTrue((Path(d) / 'cmp' / 'erkek' / 'am_michael_mastered.wav').is_file())
            m = rows['af_heart']['mastering']
            self.assertAlmostEqual(m['after']['integrated_lufs'], -14.0, delta=1.0)
            self.assertLessEqual(m['after']['true_peak_dbtp'], -1.0)
            self.assertAlmostEqual(m['duration_before'], m['duration_after'], delta=0.05)
            self.assertIn('naturalness_1_5', (Path(d) / 'cmp' / 'listening_sheet.csv').read_text(encoding='utf-8-sig'))
            conf = Path(d) / 'voice.json'
            conf.write_text(json.dumps({'engine': 'kokoro', 'kokoro': {'voice': 'af_heart'}}))
            out = voice.voice_select('am_michael', Path(d) / 'cmp' / 'voice_compare_report.json', True, conf)
            self.assertEqual(json.loads(conf.read_text())['kokoro']['voice'], 'am_michael')
            self.assertTrue(json.loads(conf.read_text())['post_process']['enabled'])
            self.assertTrue(Path(out['backup']).is_file())
            with self.assertRaises(ValueError):
                voice.voice_select('zz_missing', Path(d) / 'cmp' / 'voice_compare_report.json', None, conf)
            with self.assertRaises(FileExistsError):
                voice.voice_compare(draft, ['af_heart'], Path(d) / 'cmp', cfg, engines={'kokoro': Tone()},
                                    whisper=whisper, available=['af_heart'])


if __name__ == '__main__':
    unittest.main()
