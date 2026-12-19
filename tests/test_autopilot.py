"""Unattended PRIVATE production/upload: authorization window, TSI daily limit (idempotent re-runs), slots,
STOP/revoke, lock, topic exclusion, OAuth stop, ComfyUI start/reuse/shutdown, job folders, retries.

YouTube and ComfyUI are faked; FFmpeg is real. Nothing here reaches the network or a GPU.
"""
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from _helpers import ROOT, load
from test_upload_flow import HAS_FFMPEG, CHANNEL, FakeHttpError, FakeInsert, FakeYT, UploadEnv, auto, uploader

import autopilot as ap  # noqa: E402
import comfy_runtime as cr  # noqa: E402
import hw_guard  # noqa: E402
import smoke_test  # noqa: E402


class FakeMonitor:
    """Hardware guard stand-in: records calls, optional scripted state."""

    def __init__(self, state='ok', reason=''):
        self.state, self.calls = state, []
        self.policy = type('P', (), {'reason': reason, 'state': state})()

    def start(self):
        self.calls.append('start')
        return self

    def stop(self):
        self.calls.append('stop')

    def wait_until_safe(self):
        self.calls.append('wait')
        if self.state in ('emergency', 'stop'):
            raise hw_guard.ThermalStop(self.policy.reason)

    def summary(self):
        return {'samples': 3, 'gpu_temp_c': {'max': 66, 'mean': 60}, 'vram_used_mib': {'max': 4213, 'mean': 3000},
                'power_w': {'max': 69, 'mean': 50}, 'vram_total_mib': 6144, 'ram_available_mb_min': 5000,
                'final_state': self.state, 'events': []}

    def write_timeline(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text('t_seconds\n')
        return Path(path)

script = load('ap_script', 'src/10_script_generation.py')
TSI = ap.TSI


def policy_for(now, limit=2, **over):
    auto_cfg = {'enabled': True, 'privacy': 'private', 'expected_channel_id': CHANNEL,
                'window_start': (now - timedelta(days=1)).isoformat(), 'window_end': (now + timedelta(days=1)).isoformat(),
                'daily_limits': {'default': 0, 'by_date_tsi': {ap.tsi_day(now): limit}, 'hard_max_per_day': 3},
                'max_attempts_per_video': 2, 'requires_fact_check_verified': False,
                'excluded_topics': ['Space', 'Technology'], 'excluded_title_keywords': ['gps', 'magma', 'lava']}
    auto_cfg.update(over)
    real = json.loads((ROOT / 'config' / 'upload_policy.json').read_text())
    return dict(real, autonomous_private_upload=auto_cfg,
                schedule={'enabled': True, 'hours_tsi': [], 'videos_per_slot': 1, 'slot_grace_minutes': 45})


class TestRules(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.now = datetime(2026, 12, 17, 7, 10, tzinfo=timezone.utc)  # 10:10 TSI

    def tearDown(self):
        self.tmp.cleanup()

    def test_authorization_window_stop_revoke(self):
        pol = json.loads((ROOT / 'config' / 'upload_policy.json').read_text())
        stop = self.d / 'STOP'
        ap.authorization(pol, self.now, {}, stop)
        self.assertEqual(pol['autonomous_private_upload']['privacy'], 'private')
        self.assertFalse(pol['public_publish']['enabled'])
        end = datetime(2026, 12, 20, 20, 59, tzinfo=timezone.utc)  # 23:59 TSI
        ap.authorization(pol, end, {}, stop)
        for when in (end + timedelta(minutes=1), datetime(2026, 12, 15, 20, 0, tzinfo=timezone.utc)):
            with self.assertRaises(ap.AutopilotStop) as c:
                ap.authorization(pol, when, {}, stop)
            self.assertEqual(c.exception.code, 'outside_window')
        with self.assertRaises(ap.AutopilotStop) as c:
            ap.authorization(pol, self.now, {'revoked': True}, stop)
        self.assertEqual(c.exception.code, 'revoked')
        stop.write_text('x')
        with self.assertRaises(ap.AutopilotStop) as c:
            ap.authorization(pol, self.now, {}, stop)
        self.assertEqual(c.exception.code, 'stop_file')
        bad = json.loads(json.dumps(pol))
        bad['autonomous_private_upload']['privacy'] = 'unlisted'
        with self.assertRaises(ap.AutopilotStop):
            ap.authorization(bad, self.now, {}, self.d / 'none')

    def test_user_calendar_and_tsi_day_counting(self):
        pol = json.loads((ROOT / 'config' / 'upload_policy.json').read_text())
        a = pol['autonomous_private_upload']
        self.assertEqual([ap.day_limit(a, f'2026-12-{d}', {}) for d in range(16, 22)], [2, 4, 3, 5, 3, 0])  # 17 Ara: kullanici onayli +1
        self.assertEqual(ap.day_limit(a, '2026-12-17', {'day_limits': {'2026-12-17': 9}}), 4)  # tarihe ozel sert sinir
        self.assertEqual(ap.day_limit(a, '2026-12-18', {'day_limits': {'2026-12-18': 9}}), 3)  # diger gunler 3
        index = {'a': {'mode': ap.MODE, 'uploaded_at': '2026-12-16T21:30:00+00:00'},   # 17 Dec 00:30 TSI
                 'b': {'mode': ap.MODE, 'uploaded_at': '2026-12-16T20:30:00+00:00'},   # 16 Dec 23:30 TSI
                 'c': {'mode': 'private_integration_test', 'uploaded_at': '2026-12-17T08:00:00+00:00'}}
        self.assertEqual(ap.remaining_today(pol, index, self.now, {}), (3, 4, 1))

    def test_due_slots_same_day_catch_up_without_accumulating_days(self):
        pol = {'schedule': {'enabled': True, 'hours_tsi': ['10:00', '14:00', '18:00']}}
        at_1510 = datetime(2026, 12, 17, 12, 10, tzinfo=timezone.utc)  # 15:10 TSI: PC started late
        self.assertEqual(ap.due_slots(pol, at_1510, {}), ['2026-12-17T10:00', '2026-12-17T14:00'])
        self.assertEqual(ap.due_slots(pol, at_1510, {'slots_done': ['2026-12-17T10:00']}), ['2026-12-17T14:00'])
        self.assertEqual(ap.due_slots(pol, at_1510 - timedelta(hours=6), {}), [])  # 09:10: nothing yet
        # next day 09:00 / 00:30 TSI: yesterday's unrun 18:00 is NOT carried over
        self.assertEqual(ap.due_slots(pol, datetime(2026, 12, 18, 6, 0, tzinfo=timezone.utc), {}), [])
        self.assertEqual(ap.due_slots(pol, datetime(2026, 12, 17, 21, 30, tzinfo=timezone.utc), {}), [])
        with self.assertRaises(ap.AutopilotStop):
            ap.due_slots({'schedule': {'enabled': False, 'hours_tsi': ['10:00']}}, at_1510, {})

    def test_queue_retry_and_connectivity_timing(self):
        cfg = ap.queue_cfg(json.loads((ROOT / 'config' / 'upload_policy.json').read_text()))
        self.assertEqual(cfg['offline_retry_minutes'], 20)
        self.assertEqual(cfg['max_catchup_per_run'], 3)
        state_path = self.d / 'state.json'
        net = ap.record_net(False, self.now, cfg, state_path)
        self.assertEqual(ap.parse_time(net['next_check_at']) - self.now, timedelta(minutes=20))
        st = ap.read_state(state_path)
        self.assertFalse(ap.net_check_due(st, self.now + timedelta(minutes=19), cfg))
        self.assertTrue(ap.net_check_due(st, self.now + timedelta(minutes=20), cfg))
        self.assertTrue(ap.net_check_due(st, self.now + timedelta(minutes=1), cfg, force=True))  # start-up / slot
        later = ap.record_net(False, self.now + timedelta(minutes=20), cfg, state_path)
        self.assertEqual(later['offline_since'], self.now.isoformat())  # outage start kept
        self.assertTrue(ap.is_network_error(ConnectionResetError('x')))
        self.assertTrue(ap.is_network_error(OSError('[WinError 11001] getaddrinfo failed')))
        self.assertFalse(ap.is_network_error(RuntimeError('HTTP 403 quotaExceeded')))
        job = {'upload_api_errors': 1}
        self.assertEqual(ap.parse_time(ap.retry_after(job, self.now, cfg, False)) - self.now, timedelta(minutes=20))
        job['upload_api_errors'] = 3
        self.assertEqual(ap.parse_time(ap.retry_after(job, self.now, cfg, False)) - self.now, timedelta(minutes=80))
        self.assertEqual(ap.parse_time(ap.retry_after(job, self.now, cfg, True)) - self.now, timedelta(minutes=20))

    def test_slots_are_never_made_up(self):  # legacy single-slot helper (kept for older callers)
        pol = {'schedule': {'enabled': True, 'hours_tsi': ['10:00', '18:00'], 'slot_grace_minutes': 45}}
        self.assertEqual(ap.due_slot(pol, self.now, {}), '2026-12-17T10:00')
        with self.assertRaises(ap.AutopilotStop) as c:
            ap.due_slot(pol, self.now, {'slots_done': ['2026-12-17T10:00']})
        self.assertEqual(c.exception.code, 'slot_done')
        with self.assertRaises(ap.AutopilotStop) as c:  # PC was off at 10:00 -> no catch-up at 13:00
            ap.due_slot(pol, self.now + timedelta(hours=3), {})
        self.assertEqual(c.exception.code, 'not_slot_time')
        with self.assertRaises(ap.AutopilotStop):
            ap.due_slot({'schedule': {'enabled': False, 'hours_tsi': ['10:00']}}, self.now, {})

    def test_lock_single_run_and_stale_lock_kept(self):
        lock = self.d / 'autopilot.lock'
        first = ap.RunLock(lock).acquire()
        with self.assertRaises(ap.AutopilotStop) as c:
            ap.RunLock(lock).acquire()
        self.assertEqual(c.exception.code, 'already_running')
        first.release()
        lock.write_text(json.dumps({'pid': 999999999, 'started_at': 'x'}))
        held = ap.RunLock(lock, alive=lambda pid: False).acquire()
        self.assertTrue(held.held)
        self.assertEqual(len(list(self.d.glob('autopilot_lock_stale_*.json'))), 1)
        held.release()

    def test_topic_exclusion(self):
        pol = policy_for(self.now)
        titles = {t: b['title'] for t, b in script.BRIEFS.items()}
        out = ap.excluded_topics(pol, {'x': {'topic': 'Science'}}, titles, ['How does a rainbow form?'], {'Honey'})
        for t in ('Space', 'Technology', 'Science', 'Rainbows', 'Honey'):
            self.assertIn(t, out)
        self.assertGreaterEqual(len([t for t in titles if t not in out]), 12)
        for t in titles.values():
            self.assertNotRegex(t.lower(), 'magma|lava')


class TestLibrary(unittest.TestCase):
    def test_library_has_enough_new_topics_with_claims_and_sources(self):
        lib = json.loads(script.LIBRARY.read_text(encoding='utf-8'))['scripts']
        self.assertGreaterEqual(len(lib), 12)
        self.assertTrue(set(lib) <= set(script.SHORT_SCRIPTS) and set(lib) <= set(script.BRIEFS))
        for topic, e in lib.items():
            self.assertTrue(e['claims'] and e['source_candidates'][0].startswith('https://'))
            words = sum(len(b['text'].split()) for b in e['beats'])
            self.assertTrue(55 <= words <= 80, (topic, words))
            shots = [b['visual']['shot'] for b in e['beats']]
            self.assertTrue(all(s in ('wide', 'medium', 'close', 'macro', 'extreme_close') for s in shots))
        self.assertEqual(script.BRIEFS['Space']['title'], 'Why does the Moon have phases?')  # built-ins untouched


class FakeHTTP:
    def __init__(self, alive_after=0, object_info=None, queue=None):
        self.calls, self.alive_after = 0, alive_after
        self.object_info = object_info if object_info is not None else full_object_info()
        self.queue = queue or {'queue_running': [], 'queue_pending': []}

    def __call__(self, url, timeout):
        if url.endswith('/system_stats'):
            self.calls += 1
            if self.calls <= self.alive_after:
                raise OSError('down')
            return {}
        if url.endswith('/object_info'):
            return self.object_info
        if url.endswith('/queue'):
            return self.queue
        raise OSError(url)


def full_object_info():
    classes, models = cr.required_from_workflows(['workflows/flux_schnell_t2i.json', 'workflows/ltx_i2v_576x1024.json'])
    info = {c: {'input': {'required': {}}} for c in classes}
    for (cls, key), value in models.items():
        info[cls]['input']['required'][key] = [[value, 'other.safetensors']]
    return info


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class TestComfyRuntime(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / 'comfy.json'
        self.cfg = {'server': 'http://127.0.0.1:8188', 'ready_timeout_seconds': 60, 'poll_seconds': 5,
                    'close_after_run': True, 'launch_mode': 'python_main', 'python': __file__, 'main_py': __file__,
                    'required_workflows': ['workflows/flux_schnell_t2i.json', 'workflows/ltx_i2v_576x1024.json']}
        self.popen_calls = []
        self.saved_log = cr.LOG_DIR
        cr.LOG_DIR = Path(self.tmp.name) / 'logs'

    def tearDown(self):
        cr.LOG_DIR = self.saved_log
        self.tmp.cleanup()

    def popen(self, cmd, **kw):
        self.popen_calls.append(cmd)
        return type('P', (), {'pid': 4242, 'returncode': None, 'poll': lambda self: None})()

    def ensure(self, http, procs=()):
        clock = Clock()
        return cr.ensure_ready(self.cfg, get=http, processes=lambda: list(procs), popen=self.popen,
                               sleep=clock.sleep, clock=clock, start_time=lambda pid: 'T0', state_path=self.state)

    def test_reuses_running_server_and_never_closes_it(self):
        info = self.ensure(FakeHTTP())
        self.assertEqual((info['action'], info['owned']), ('reused_existing', False))
        self.assertEqual(self.popen_calls, [])
        kills = []
        self.assertEqual(cr.shutdown(info, self.cfg, get=FakeHTTP(), kill=kills.append, state_path=self.state),
                         'not_owned_left_running')
        self.assertEqual(kills, [])

    def test_waits_for_starting_process_without_second_launch(self):
        info = self.ensure(FakeHTTP(alive_after=3), procs=[{'pid': 7, 'name': 'python.exe'}])
        self.assertEqual(info['action'], 'waited_existing_process')
        self.assertEqual(self.popen_calls, [])

    def test_starts_once_waits_models_and_closes_only_own_idle_process(self):
        info = self.ensure(FakeHTTP(alive_after=4))
        self.assertEqual((info['action'], info['owned'], info['pid']), ('started', True, 4242))
        self.assertEqual(len(self.popen_calls), 1)
        self.assertIn('--listen', self.popen_calls[0])
        kills = []
        busy = FakeHTTP(queue={'queue_running': [1], 'queue_pending': []})
        st = lambda pid: 'T0'  # noqa: E731
        self.assertEqual(cr.shutdown(info, self.cfg, get=busy, kill=kills.append, start_time=st, state_path=self.state,
                                     sleep=lambda s: None), 'queue_busy_left_running')
        self.assertEqual(cr.shutdown(info, self.cfg, get=FakeHTTP(), kill=kills.append, start_time=lambda pid: 'OTHER',
                                     state_path=self.state, sleep=lambda s: None), 'owned_process_gone_or_changed')
        http = FakeHTTP()

        def fake_kill(pid):
            kills.append(pid)

        def fake_start_time(pid):
            return None if pid in kills else 'T0'

        def fake_http(url, timeout):
            if kills:
                raise OSError('server stopped')
            return http(url, timeout)

        self.assertEqual(cr.shutdown(
            info, self.cfg, get=fake_http, kill=fake_kill,
            start_time=fake_start_time, state_path=self.state,
            sleep=lambda s: None
        ), 'closed')
        self.assertEqual(kills, [4242])
        self.assertTrue(json.loads(self.state.read_text())['closed_at'])

    def test_missing_model_times_out_and_stops_own_process(self):
        info = full_object_info()
        cls = 'CheckpointLoaderSimple'
        info[cls]['input']['required']['ckpt_name'] = [['something_else.safetensors']]
        killed = []
        saved = cr.kill_tree
        cr.kill_tree = killed.append
        try:
            with self.assertRaises(cr.ComfyUIError) as c:
                self.ensure(FakeHTTP(object_info=info))
            # server answering but already running -> reuse path also refuses missing model
            self.assertIn('ltxv-2b', str(c.exception))
            with self.assertRaises(cr.ComfyUIError):
                self.ensure(FakeHTTP(alive_after=2, object_info=info))
        finally:
            cr.kill_tree = saved
        self.assertEqual(killed, [4242])
        self.assertTrue(json.loads(self.state.read_text())['closed_at'])

    def test_remote_server_refused(self):
        with self.assertRaises(ValueError):
            cr.ensure_ready(dict(self.cfg, server='http://192.168.1.5:8188'), get=FakeHTTP())


@unittest.skipUnless(HAS_FFMPEG, 'ffmpeg yok')
class AutopilotEnv(UploadEnv):
    def setUp(self):
        super().setUp()
        d = Path(self.tmp.name)
        self.now = datetime.now(timezone.utc)
        self.policy = policy_for(self.now)
        self.saved_ap = {k: getattr(ap, k) for k in ('STATE', 'STOP', 'LOCK')}
        ap.STATE, ap.STOP, ap.LOCK = d / 'automation' / 'state.json', d / 'automation' / 'STOP', d / 'automation' / 'lock'
        self.saved_more = {k: getattr(auto, k) for k in ('JOBS', 'ATTENTION', 'LAST_RUN', 'ROOT', 'PLAN_PATH', 'PROGRESS')}
        auto.JOBS, auto.ATTENTION, auto.LAST_RUN = d / 'jobs', d / 'automation' / 'ATTENTION.txt', d / 'automation' / 'LAST.txt'
        auto.PROGRESS = d / 'automation' / 'PROGRESS.json'
        auto.ROOT, auto.PLAN_PATH = d, d / 'plan.json'
        inner = auto.load
        test = self

        class AuthRequired(RuntimeError):
            pass
        self.AuthRequired = AuthRequired
        self.service_error = None

        def fake_load(name, filename):
            mod = inner(name, filename)
            if filename == '14_youtube_uploader.py':
                class P:
                    def __getattr__(self, item):
                        return (lambda: test.policy) if item == 'load_policy' else getattr(mod, item)
                return P()
            if filename == '15_youtube_channel.py':
                def service(interactive=True):
                    test.assertFalse(interactive)
                    raise test.service_error or AssertionError('yt verilmeliydi')
                return type('S', (), {'snapshot_ids': staticmethod(lambda yt, ch, ids: test.snapshots.append(ids)),
                                      'AuthRequired': AuthRequired, 'service': staticmethod(service)})
            return mod
        auto.load = fake_load
        self.comfy_calls = []
        self.fail_first = 0
        self.freq = 300

    def tearDown(self):
        for k, v in self.saved_ap.items():
            setattr(ap, k, v)
        for k, v in self.saved_more.items():
            setattr(auto, k, v)
        super().tearDown()

    # --- fakes -------------------------------------------------------------------------------
    def comfy(self):
        test = self

        class C:
            ComfyUIError = cr.ComfyUIError

            @staticmethod
            def ensure_ready():
                test.comfy_calls.append('start')
                return {'server': 'http://127.0.0.1:8188', 'owned': True, 'pid': 1, 'action': 'started'}

            @staticmethod
            def shutdown(info, cleanup_failed=False):
                test.comfy_calls.append('shutdown')
                return 'closed'
        return C

    def produce(self, job, excluded, server):
        test = self

        def prepare():
            allowed = sorted(t for t in script.BRIEFS if t not in excluded)
            if test.fail_first:
                test.fail_first -= 1
                raise SystemExit('URETIM KAPISI: ses suresi')
            topic = allowed[0]
            auto.DRAFT.write_text(json.dumps({
                'title': script.BRIEFS[topic]['title'], 'topic': topic, 'narration': 'a b c', 'audio_first': True,
                'production_gate': {'status': 'audio_passed'}, 'production_constraint': {'hard_max_seconds': 25.0},
                'fact_check_status': 'NOT_VERIFIED', 'decision': {'decision_type': 'heuristic_exploration'},
                'metadata': {'description': script.BRIEFS[topic]['title'] + ' A short explainer.',
                             'hashtags': ['#Shorts', '#Science']}}))

        def compose():
            test.freq += 50
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=s=720x1280:r=24', '-f', 'lavfi',
                            '-i', f'sine=f={test.freq}', '-t', '10', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest',
                            str(auto.VIDEO)], check=True)
            auto.REPORT.write_text(json.dumps({
                'video_sha256': hashlib.sha256(auto.VIDEO.read_bytes()).hexdigest(), 'qa_passed': True,
                'visual_mode': 'video_clips', 'preview_loop': False, 'human_visual_approval': 'REQUIRED',
                'duration_seconds': 10.0, 'resolution': '720x1280', 'audio_present': True}))
        steps = [('prepare', prepare), ('compose', compose), ('upload_gate', auto.check_video)]
        return auto.produce_job(job, excluded, server, steps_override=steps)

    def hw(self, preflight_ok=True, start_ok=True, monitor=None):
        """Fake pre-check + hardware guard (no nvidia-smi / real files in unit tests)."""
        return {'preflight': lambda: {'ok': preflight_ok, 'checks': [],
                                      'failed': [] if preflight_ok else ['whisper_modeli: Whisper modeli yok: x']},
                'config': {'enabled': True},
                'check_start': lambda: {'ok': start_ok, 'problems': [] if start_ok else ['GPU sicakligi 82 C > 75 C'],
                                        'samples': []},
                'cpu': lambda: {'value_c': None, 'status': 'okunamadi'},
                'monitor': lambda: monitor or FakeMonitor()}

    def run_ap(self, yt, hw=None, **kw):
        kw.setdefault('online', lambda: True)
        return auto.autopilot(yt=yt, comfy=self.comfy(), produce=self.produce, hw_check=hw or self.hw(), **kw)



class TestAutopilotRun(AutopilotEnv):
    def test_two_private_uploads_then_daily_limit_holds_on_rerun(self):
        yt = FakeYT()
        self.assertEqual(self.run_ap(yt, count=2), 0)
        self.assertEqual(len(yt.inserts), 2)
        self.assertTrue(all(b['status']['privacyStatus'] == 'private' for b in yt.inserts))
        index = json.loads(auto.UPLOAD_INDEX.read_text())
        recs = [r for r in index.values() if r['mode'] == ap.MODE]
        self.assertEqual(len(recs), 2)
        self.assertTrue(all(r['public_allowed'] is False and r['performance_signal'] is False for r in recs))
        topics = {r['topic'] for r in recs}
        self.assertEqual(len(topics), 2)
        self.assertFalse(topics & {'Space', 'Technology'})
        jobs = auto.list_jobs()
        self.assertEqual(sorted(j['status'] for j in jobs), ['uploaded', 'uploaded'])
        for j in jobs:
            d = auto.JOBS / j['job_id']
            for f in ('shorts.mp4', 'motion_render_report.json', 'video_script_draft.json', 'upload_result.json'):
                self.assertTrue((d / f).is_file(), f)
        self.assertEqual(self.comfy_calls, ['start', 'shutdown'])
        # same command again: limit reached, no GPU work, no upload
        self.assertEqual(self.run_ap(yt, count=2), 0)
        self.assertEqual(len(yt.inserts), 2)
        self.assertEqual(self.comfy_calls, ['start', 'shutdown'])
        self.assertIn('Gunluk sinir dolu', auto.LAST_RUN.read_text())

    def test_failed_production_retried_once_and_no_upload_on_failure(self):
        self.fail_first = 1
        yt = FakeYT()
        self.assertEqual(self.run_ap(yt, count=1), 2)  # one failed job is reported
        self.assertEqual(len(yt.inserts), 1)
        self.assertEqual(sorted(j['status'] for j in auto.list_jobs()), ['failed', 'uploaded'])
        self.fail_first = 5
        self.policy = policy_for(self.now, limit=3)
        self.assertEqual(self.run_ap(yt, count=1), 2)  # bounded: 2 attempts, both fail, nothing uploaded
        self.assertEqual(len(yt.inserts), 1)
        self.assertIn('Ayni hata art arda', auto.LAST_RUN.read_text())  # reported, run was ending anyway
        self.assertTrue(auto.ATTENTION.read_text())

    def test_qa_failure_never_uploads(self):
        yt = FakeYT()

        def failing_gate():
            raise RuntimeError('Otomatik QA basarisiz: test')
        code = auto.autopilot(yt=yt, comfy=self.comfy(), count=1, produce=lambda j, e, s: auto.produce_job(
            j, e, s, steps_override=[('upload_gate', failing_gate)]), hw_check=self.hw(), online=lambda: True)
        self.assertEqual(code, 2)
        self.assertEqual(yt.inserts, [])
        self.assertEqual({j['status'] for j in auto.list_jobs()}, {'failed'})

    def test_stops_before_any_work(self):
        yt = FakeYT()
        ap.STOP.parent.mkdir(parents=True, exist_ok=True)
        ap.STOP.write_text('x')
        self.assertEqual(self.run_ap(yt, count=2), 4)
        ap.STOP.rename(ap.STOP.with_name('STOP_cleared'))
        ap.write_state({'revoked': True, 'revoked_at': 'now'})
        self.assertEqual(self.run_ap(yt, count=2), 4)
        self.assertEqual(self.comfy_calls, [])  # STOP / revoke: no GPU work at all
        ap.write_state({})
        other = FakeYT('UCother')
        self.assertEqual(self.run_ap(other, count=2), 4)  # wrong channel: upload refused, video stays queued
        self.assertEqual(other.inserts, [])
        self.assertEqual([j['status'] for j in auto.list_jobs()], ['ready_for_upload'])
        self.policy = policy_for(self.now, window_end=(self.now - timedelta(minutes=1)).isoformat())
        self.assertEqual(self.run_ap(yt, count=2), 0)  # window over: quiet stop
        self.assertEqual(yt.inserts, [])
        self.assertEqual([j['status'] for j in auto.list_jobs()], ['ready_for_upload'])  # kept, never deleted

    def test_oauth_invalid_stops_and_notifies_without_browser(self):
        self.service_error = self.AuthRequired('token gecersiz')
        self.assertEqual(self.run_ap(None, count=2), 3)
        self.assertIn('oauth', auto.ATTENTION.read_text())
        # offline-first: production is not blocked by OAuth; videos wait in the persistent queue
        self.assertEqual(sorted(j['status'] for j in auto.list_jobs()), ['ready_for_upload', 'ready_for_upload'])

    def test_concurrent_run_refused(self):
        ap.LOCK.parent.mkdir(parents=True, exist_ok=True)
        ap.LOCK.write_text(json.dumps({'pid': os.getpid(), 'started_at': 'x'}))
        self.assertEqual(self.run_ap(FakeYT(), count=1), 4)
        self.assertTrue(ap.LOCK.exists())  # someone else's lock is never removed

    def test_scheduled_outside_slot_is_quiet(self):
        calls = []
        self.assertEqual(self.run_ap(FakeYT(), scheduled=True, online=lambda: calls.append(1) or True), 0)
        self.assertFalse((auto.AUTO / 'runs').exists())
        self.assertEqual(calls, [])  # empty queue + no slot: no network / API / GPU at all
        self.assertEqual(self.comfy_calls, [])
        hhmm = self.now.astimezone(TSI).strftime('%H:00')
        self.policy['schedule']['hours_tsi'] = [hhmm]
        yt = FakeYT()
        self.assertEqual(self.run_ap(yt, scheduled=True), 0)
        self.assertEqual(len(yt.inserts), 1)  # due today (late start is made up the same day)
        self.assertEqual(self.run_ap(yt, scheduled=True), 0)  # same slot never runs twice
        self.assertEqual(len(yt.inserts), 1)

    # --- reliability / hardware safety (2026-12-16) -------------------------------------------
    def test_counter_start_end_and_hardware_in_last_run(self):
        yt = FakeYT()
        mon = FakeMonitor()
        self.assertEqual(self.run_ap(yt, count=1, hw=self.hw(monitor=mon)), 0)
        text = auto.LAST_RUN.read_text()
        self.assertIn('baslangic 0/2 -> bitis 1/2', text)
        self.assertIn('GPU max 66 C', text)
        self.assertIn('CPU sicakligi: okunamadi', text)
        self.assertEqual(mon.calls[0], 'start')
        self.assertEqual(mon.calls[-1], 'stop')
        self.assertIsNone(auto.ACTIVE_GUARD['monitor'])

    def test_systemic_failure_stops_without_trying_new_topics(self):
        yt, tried = FakeYT(), []

        def produce(job, excluded, server):
            def prepare():
                tried.append(job['job_id'])
                raise SystemExit('URETIM KAPISI: Whisper hizalamasi saglanamadi: RuntimeError: Whisper modeli yok: x.bin')
            return auto.produce_job(job, excluded, server, steps_override=[('prepare', prepare)])
        code = auto.autopilot(yt=yt, comfy=self.comfy(), count=2, produce=produce, hw_check=self.hw(), online=lambda: True)
        self.assertEqual(code, 6)
        self.assertEqual(len(tried), 1)  # 4 attempts were allowed; only one was spent
        text = auto.LAST_RUN.read_text()
        self.assertIn('neden [systemic] adim prepare', text)
        self.assertIn('Whisper modeli yok', text)
        self.assertIn('baslangic 0/2 -> bitis 0/2', text)
        self.assertEqual(auto.blocked_topics(min_failures=1), set())  # systemic failure does not block a topic

    def test_failed_preflight_or_hot_gpu_means_no_gpu_work(self):
        self.assertEqual(self.run_ap(FakeYT(), count=1, hw=self.hw(preflight_ok=False)), 6)
        self.assertIn('Whisper modeli yok', auto.LAST_RUN.read_text())
        self.assertEqual(self.run_ap(FakeYT(), count=1, hw=self.hw(start_ok=False)), 7)
        self.assertIn('GPU sicakligi 82 C', auto.LAST_RUN.read_text())
        self.assertEqual(self.comfy_calls, [])
        self.assertEqual(auto.list_jobs(), [])

    def test_thermal_emergency_stops_safely(self):
        mon = FakeMonitor()

        def produce(job, excluded, server):
            def prepare():
                mon.state = 'emergency'
                mon.policy.reason = 'GPU 91 C >= acil durdurma 90 C'
                raise hw_guard.ThermalStop('alt surec durduruldu')
            return auto.produce_job(job, excluded, server, steps_override=[('prepare', prepare)])
        code = auto.autopilot(yt=FakeYT(), comfy=self.comfy(), count=2, produce=produce, hw_check=self.hw(monitor=mon), online=lambda: True)
        self.assertEqual(code, 7)
        self.assertEqual(self.comfy_calls, ['start', 'shutdown'])
        self.assertEqual([j['status'] for j in auto.list_jobs()], ['stopped_thermal'])
        self.assertIn('donanim guvenligi', auto.LAST_RUN.read_text())
        self.assertIn('sicaklik', auto.ATTENTION.read_text())


class FlakyYT(FakeYT):
    """Channel lookup works `ok_calls` times, then the connection drops (network error)."""

    def __init__(self, ok_calls=1, **kw):
        super().__init__(**kw)
        self.ok_calls = ok_calls

    def channels(self):
        if self.ok_calls <= 0:
            raise ConnectionResetError('connection reset by peer')
        self.ok_calls -= 1
        return super().channels()


class QuotaYT(FakeYT):
    """Channel works, listing uploads fails with a non-network API error (HTTP 403)."""

    def playlistItems(self):
        raise FakeHttpError(403)


class DropAfterAcceptYT(FakeYT):
    """YouTube stores the video, then the client loses the response: the upload outcome is unknown locally."""
    drop = True

    def videos(self):
        base, yt = super().videos(), self

        class Drop(FakeInsert):
            def next_chunk(self, num_retries=0):
                super().next_chunk()
                raise RuntimeError('istemci yaniti alamadi')

        class V:
            def insert(self, part, body, media_body):
                yt.inserts.append(body)
                return Drop(yt, body, []) if yt.drop else FakeInsert(yt, body, [])

            def list(self, part, id):
                return base.list(part, id)
        return V()


class TestOfflineQueue(AutopilotEnv):
    """Offline-first production + persistent upload queue + same-day slot catch-up (2026-12-16 gece)."""

    def setUp(self):
        super().setUp()
        if self.now.astimezone(TSI).hour >= 23 or self.now.astimezone(TSI).strftime('%H:%M') < '00:05':
            self.skipTest('TSI gun sinirina yakin; zaman kaydirmali test atlandi')

    def at(self, minutes):
        return lambda: self.now + timedelta(minutes=minutes)

    def statuses(self):
        return sorted(j['status'] for j in auto.list_jobs())

    def test_offline_production_queues_then_reboot_uploads_in_order(self):
        self.assertEqual(self.run_ap(None, count=2, online=lambda: False), 0)  # no internet: still produces
        self.assertEqual(self.statuses(), ['ready_for_upload', 'ready_for_upload'])
        self.assertEqual(self.comfy_calls, ['start', 'shutdown'])
        text = auto.LAST_RUN.read_text()
        self.assertIn('internet yok: kanal bilgisi dogrulanamadi', text)
        self.assertIn('0 yuklendi, 2 uretildi, kuyrukta 2', text)
        net = ap.read_state()['net']
        self.assertFalse(net['online'])
        self.assertEqual(ap.parse_time(net['next_check_at']) - ap.parse_time(net['last_check_at']), timedelta(minutes=20))
        for j in auto.list_jobs():  # persistent queue entry: SHA256 + QA report + job id on disk
            self.assertEqual(j['video_sha256'], hashlib.sha256((auto.JOBS / j['job_id'] / 'shorts.mp4').read_bytes()).hexdigest())
            self.assertTrue((auto.JOBS / j['job_id'] / 'motion_render_report.json').is_file())
            self.assertTrue(j['queued_at'])
        order = [j['topic'] for j in auto.upload_queue()]
        # "reboot": a fresh run with internet back -> queued videos uploaded oldest first, no new GPU work
        yt = FakeYT()
        self.assertEqual(self.run_ap(yt, count=2), 0)
        self.assertEqual([b['snippet']['title'] for b in yt.inserts], [script.BRIEFS[t]['title'] for t in order])
        self.assertEqual(self.comfy_calls, ['start', 'shutdown'])
        self.assertEqual(self.statuses(), ['uploaded', 'uploaded'])
        self.assertIn('kanal dogrulandi', auto.LAST_RUN.read_text())
        self.assertEqual(self.run_ap(yt, count=2), 0)  # daily limit: never a third upload / re-upload
        self.assertEqual(len(yt.inserts), 2)

    def test_offline_recheck_every_20_minutes_forced_at_startup(self):
        self.assertEqual(self.run_ap(None, count=1, online=lambda: False, now=self.at(0)), 0)
        calls = []

        def net(result):
            return lambda: calls.append(result) or result
        self.assertEqual(self.run_ap(None, scheduled=True, online=net(False), now=self.at(5)), 0)
        self.assertEqual(calls, [])  # within 20 min: no check, no report
        self.assertEqual(self.run_ap(None, scheduled=True, online=net(False), now=self.at(6), startup=True), 0)
        self.assertEqual(calls, [False])  # Windows start / logon: checked immediately
        self.assertEqual(self.run_ap(None, scheduled=True, online=net(False), now=self.at(20)), 0)
        self.assertEqual(calls, [False])  # next check is 20 min after the LAST check (06 -> 26)
        self.assertEqual(self.run_ap(None, scheduled=True, online=net(False), now=self.at(27)), 0)
        self.assertEqual(calls, [False, False])
        yt = FakeYT()
        self.assertEqual(self.run_ap(yt, scheduled=True, online=net(True), now=self.at(48)), 0)
        self.assertEqual(len(yt.inserts), 1)  # connection back -> queue uploaded
        self.assertEqual(self.comfy_calls, ['start', 'shutdown'])  # connectivity checks never start ComfyUI

    def test_catch_up_counts_queue_before_new_production(self):
        local = self.now.astimezone(TSI)
        self.policy['schedule']['hours_tsi'] = ['00:00', local.strftime('%H:%M')]  # two due slots today
        self.assertEqual(self.run_ap(None, count=1, online=lambda: False), 0)  # 1 waiting video, limit 2
        self.assertEqual(self.run_ap(None, scheduled=True, online=lambda: False), 0)
        self.assertEqual(self.statuses(), ['ready_for_upload', 'ready_for_upload'])  # only 1 new (2 slots - 1 queued)
        self.assertIn('1 slot kuyruk/gunluk sinirla karsilandi', auto.LAST_RUN.read_text())
        self.assertEqual(self.run_ap(None, scheduled=True, online=lambda: False), 0)  # slots done: nothing more
        self.assertEqual(len(auto.list_jobs()), 2)
        yt = FakeYT()
        self.assertEqual(self.run_ap(yt, count=3), 0)  # manual run online: uploads queue, limit 2 respected
        self.assertEqual(len(yt.inserts), 2)
        self.assertEqual(len(auto.list_jobs()), 2)
        self.assertEqual(self.comfy_calls, ['start', 'shutdown', 'start', 'shutdown'])

    def test_catch_up_bounded_by_hard_max_and_queue_first(self):
        self.policy = policy_for(self.now, limit=3)
        self.policy['schedule']['hours_tsi'] = ['00:00', '00:01', '00:02', '00:03']
        self.policy['upload_queue'] = {'max_catchup_per_run': 3}
        yt = FakeYT()
        self.assertEqual(self.run_ap(yt, scheduled=True), 0)
        self.assertEqual(len(yt.inserts), 3)
        st = ap.read_state()
        self.assertEqual(len([s for s in st['slots_done'] if s.startswith(ap.tsi_day(self.now))]), 3)
        self.assertEqual(self.run_ap(yt, scheduled=True), 0)  # 4th slot: hard daily max 3 -> no 4th upload
        self.assertEqual(len(yt.inserts), 3)
        self.assertEqual(len(auto.list_jobs()), 3)

    def test_daily_limit_keeps_rest_of_queue_for_tomorrow(self):
        self.assertEqual(self.run_ap(None, count=2, online=lambda: False), 0)
        self.policy = policy_for(self.now, limit=1)
        yt = FakeYT()
        self.assertEqual(self.run_ap(yt), 0)
        self.assertEqual(len(yt.inserts), 1)
        self.assertEqual(self.statuses(), ['ready_for_upload', 'uploaded'])
        self.assertEqual(self.run_ap(yt), 0)
        self.assertEqual(len(yt.inserts), 1)
        self.assertIn('Gunluk sinir dolu', auto.LAST_RUN.read_text())

    def test_network_drop_during_upload_keeps_video_queued(self):
        self.assertEqual(self.run_ap(None, count=1, online=lambda: False), 0)
        yt = FlakyYT(ok_calls=1)  # channel verified, then the line drops before the insert
        self.assertEqual(self.run_ap(yt), 0)
        self.assertEqual(yt.inserts, [])
        job = auto.list_jobs()[0]
        self.assertEqual(job['status'], 'ready_for_upload')
        self.assertEqual(job.get('upload_attempts', 0), 0)  # network errors do not use up attempts
        self.assertEqual(job['upload_network_errors'], 1)
        self.assertIn('baglanti kesildi', auto.LAST_RUN.read_text())
        self.assertFalse((auto.AUTO / 'upload_pending.json').exists())

    def test_api_error_backs_off_then_blocks_without_deleting(self):
        self.assertEqual(self.run_ap(None, count=1, online=lambda: False), 0)
        job = auto.list_jobs()[0]
        cfg = dict(ap.QUEUE_DEFAULTS, max_api_error_attempts=2)
        a = self.policy['autonomous_private_upload']
        self.assertEqual(auto.upload_job(job, a, QuotaYT(), cfg, self.now), 'api_error')
        self.assertEqual(job['status'], 'ready_for_upload')
        self.assertEqual(ap.parse_time(job['next_upload_at']) - self.now, timedelta(minutes=20))
        self.assertEqual(auto.upload_queue(self.now + timedelta(minutes=10)), [])  # waiting for backoff
        self.assertEqual(len(auto.upload_queue(self.now + timedelta(minutes=21))), 1)
        self.assertEqual(auto.upload_job(job, a, QuotaYT(), cfg, self.now), 'api_error')
        self.assertEqual(job['status'], 'upload_blocked')
        self.assertTrue((auto.JOBS / job['job_id'] / 'shorts.mp4').is_file())  # kept for a person to review

    def test_no_double_upload_after_unknown_outcome_or_known_sha(self):
        self.policy = policy_for(self.now, limit=1)
        yt = DropAfterAcceptYT()
        self.assertEqual(self.run_ap(yt, count=1), 0)
        self.assertEqual(len(yt.inserts), 1)
        self.assertEqual(self.statuses(), ['upload_unconfirmed'])
        self.assertIn('[yukleme]', auto.ATTENTION.read_text())
        yt.drop = False
        self.assertEqual(self.run_ap(yt, count=1), 0)  # reconciled from the channel, NOT uploaded again
        self.assertEqual(len(yt.inserts), 1)
        self.assertEqual(self.statuses(), ['uploaded'])
        self.assertEqual(len(auto.read_index()), 1)
        self.assertEqual(self.comfy_calls, ['start', 'shutdown'])
        # a queued job whose SHA is already in the upload index is marked, never re-uploaded
        self.policy = policy_for(self.now, limit=3)
        job = auto.list_jobs()[0]
        job.update(status='ready_for_upload')
        auto.job_write(job)
        self.assertEqual(auto.upload_job(job, self.policy['autonomous_private_upload'], yt), 'already')
        self.assertEqual(len(yt.inserts), 1)

    def test_changed_video_sha_is_never_uploaded(self):
        self.assertEqual(self.run_ap(None, count=1, online=lambda: False), 0)
        job = auto.list_jobs()[0]
        with open(auto.JOBS / job['job_id'] / 'shorts.mp4', 'ab') as f:
            f.write(b'x')
        yt = FakeYT()
        self.assertEqual(self.run_ap(yt), 2)  # reported as a problem
        bad = script.BRIEFS[job['topic']]['title']
        self.assertNotIn(bad, [b['snippet']['title'] for b in yt.inserts])  # tampered video never uploaded
        blocked = [j for j in auto.list_jobs() if j['job_id'] == job['job_id']][0]
        self.assertEqual(blocked['status'], 'upload_blocked')
        self.assertTrue((auto.JOBS / job['job_id'] / 'shorts.mp4').is_file())  # kept, not deleted

    def test_authorization_end_keeps_queue(self):
        self.assertEqual(self.run_ap(None, count=1, online=lambda: False), 0)
        calls = []
        self.policy = policy_for(self.now, window_end=(self.now - timedelta(seconds=1)).isoformat())
        self.assertEqual(self.run_ap(FakeYT(), startup=True, scheduled=True, online=lambda: calls.append(1) or True), 0)
        self.assertEqual(calls, [])
        self.assertEqual(self.statuses(), ['ready_for_upload'])
        self.assertTrue((auto.JOBS / auto.list_jobs()[0]['job_id'] / 'shorts.mp4').is_file())
        real = json.loads((ROOT / 'config' / 'upload_policy.json').read_text())['autonomous_private_upload']
        self.assertEqual(ap.parse_time(real['window_end']), datetime(2026, 12, 20, 20, 59, tzinfo=timezone.utc))

    def test_heavy_work_defers_production_and_keeps_slots_due(self):
        self.policy['schedule']['hours_tsi'] = ['00:00']
        heavy = ap.LOCK.with_name('heavy_work.lock')
        heavy.parent.mkdir(parents=True, exist_ok=True)
        heavy.write_text(json.dumps({'pid': os.getpid(), 'heavy_work': 'dm_benchmark',
                                     'started_at': datetime.now(timezone.utc).isoformat()}))
        self.assertEqual(self.run_ap(FakeYT(), scheduled=True), 0)
        self.assertEqual(self.comfy_calls, [])  # no GPU work on top of training
        self.assertEqual(ap.read_state().get('slots_done') or [], [])  # slot still due later today
        self.assertIn('agir is suruyor', (auto.AUTO / 'SCHEDULER_CHECK.txt').read_text(encoding='utf-8'))
        heavy.rename(heavy.with_name('heavy_done'))
        yt = FakeYT()
        self.assertEqual(self.run_ap(yt, scheduled=True), 0)
        self.assertEqual(len(yt.inserts), 1)  # made up once the heavy work ended

    def test_scheduler_check_never_overwrites_production_report(self):
        self.assertEqual(self.run_ap(FakeYT(), count=1), 0)
        report = auto.LAST_RUN.read_text(encoding='utf-8')
        self.assertIn('1 yuklendi, 1 uretildi', report)
        prog = json.loads(auto.PROGRESS.read_text(encoding='utf-8'))
        self.assertEqual(prog['state'], 'finished')
        self.assertEqual(prog['steps_total'], 3)
        ap.LOCK.write_text(json.dumps({'pid': os.getpid(), 'started_at': 'x'}))  # a long production is running
        self.policy['schedule']['hours_tsi'] = ['00:00']
        self.assertEqual(self.run_ap(FakeYT(), scheduled=True), 0)  # 20-min wake: refused quietly
        self.assertEqual(auto.LAST_RUN.read_text(encoding='utf-8'), report)
        self.assertIn('Baska bir uretim calisiyor', (auto.AUTO / 'SCHEDULER_CHECK.txt').read_text(encoding='utf-8'))
        self.assertEqual(self.run_ap(FakeYT(), count=1), 4)  # a MANUAL run is still told (code 4)
        self.assertEqual(auto.LAST_RUN.read_text(encoding='utf-8'), report)

    def test_eta_from_measured_step_history(self):
        hist = {'prepare': {'median': 10.0, 'n': 3}, 'images': {'median': 180.0, 'n': 3}, 'clips': {'median': 300.0, 'n': 3}}
        self.assertEqual(auto.eta_seconds(['prepare', 'images', 'clips'], 1, 60.0, hist), 420)
        self.assertEqual(auto.eta_seconds(['prepare', 'images', 'clips'], 2, 400.0, hist), 0)
        self.assertIsNone(auto.eta_seconds(['prepare', 'compose'], 0, 0.0, hist))  # no measurement -> no guess


class TestSmokeTest(unittest.TestCase):
    """smoke-test: ComfyUI start + monitor + safe shutdown, no upload, writes only under its own folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def deps(self, start_ok=True, monitor=None, ready_error=None):
        calls = self

        def ensure_ready():
            calls.calls.append('start')
            if ready_error:
                raise cr.ComfyUIError(ready_error)
            return {'server': 'http://127.0.0.1:8188', 'owned': True, 'pid': 7, 'action': 'started', 'models_verified': True}
        return {'hw_config': {'enabled': True}, 'lock_path': self.d / 'lock',
                'check_start': lambda: {'ok': start_ok, 'problems': [] if start_ok else ['GPU sicakligi 82 C'],
                                        'samples': [{'gpu_temp_c': 47}]},
                'cpu': lambda: {'value_c': None, 'status': 'okunamadi'},
                'monitor': lambda: monitor or FakeMonitor(), 'ensure_ready': ensure_ready,
                'shutdown': lambda info: calls.calls.append('shutdown') or 'closed',
                'processes': lambda: [], 'sleep': lambda s: None,
                'generate': lambda server, out: calls.calls.append('flux') or {'seconds': 1.0, 'exists': True}}

    def report(self):
        return json.loads(next(self.d.glob('out/*/smoke_report.json')).read_text())

    def test_ok_path_starts_monitors_generates_and_closes(self):
        mon = FakeMonitor()
        self.assertEqual(smoke_test.run(True, 0, self.deps(monitor=mon), self.d / 'out', log=lambda m: None), 0)
        self.assertEqual(self.calls, ['start', 'flux', 'shutdown'])
        self.assertEqual(mon.calls[0], 'start')
        self.assertEqual(mon.calls[-1], 'stop')
        r = self.report()
        self.assertTrue(r['ok'])
        self.assertEqual(r['upload'], 'YOK (smoke test)')
        self.assertEqual(r['comfyui_processes_after'], 0)
        self.assertFalse((self.d / 'lock').exists())  # lock released
        self.assertEqual(sorted(p.name for p in self.d.iterdir()), ['out'])  # nothing written elsewhere

    def test_hot_gpu_never_starts_comfyui(self):
        self.assertEqual(smoke_test.run(True, 0, self.deps(start_ok=False), self.d / 'out', log=lambda m: None), 7)
        self.assertEqual(self.calls, [])

    def test_thermal_emergency_and_comfy_failure_still_shut_down_safely(self):
        mon = FakeMonitor(state='emergency', reason='GPU 91 C')
        self.assertEqual(smoke_test.run(True, 0, self.deps(monitor=mon), self.d / 'out', log=lambda m: None), 7)
        self.assertEqual(self.calls, ['start', 'shutdown'])
        self.assertEqual(smoke_test.run(False, 0, self.deps(ready_error='model yok'), self.d / 'out2',
                                        log=lambda m: None), 5)

    def test_refuses_while_autopilot_runs(self):
        (self.d / 'lock').write_text(json.dumps({'pid': os.getpid(), 'started_at': 'x'}))
        self.assertEqual(smoke_test.run(True, 0, self.deps(), self.d / 'out', log=lambda m: None), 4)
        self.assertEqual(self.calls, [])
        self.assertTrue((self.d / 'lock').exists())


if __name__ == '__main__':
    unittest.main()
