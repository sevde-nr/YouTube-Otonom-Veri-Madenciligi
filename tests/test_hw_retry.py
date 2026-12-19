"""Hardware-safety stop (RAM / GPU heat) on a scheduled slot: limited same-day retry after a cooldown.
Thresholds are not involved here: the retry still has to pass the (faked) start check and monitor."""
import unittest
from datetime import timedelta

import test_autopilot as ta  # module import only: its TestCase classes are not collected here

auto, ap, hw_guard, FakeYT = ta.auto, ta.ap, ta.hw_guard, ta.FakeYT


class TestReleaseSlot(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / 'state.json'

    def tearDown(self):
        self.tmp.cleanup()

    def test_limit_cooldown_and_other_day(self):
        from datetime import datetime, timezone
        now = datetime(2026, 12, 18, 11, 5, tzinfo=timezone.utc)   # 14:05 TSI
        ap.mark_slot('2026-12-18T14:00', self.state)
        r = ap.release_slot_for_retry('2026-12-18T14:00', now, 'Kritik RAM yetersizligi', {'max_per_slot': 1}, self.state)
        self.assertTrue(r['released'])
        st = ap.read_state(self.state)
        self.assertNotIn('2026-12-18T14:00', st['slots_done'])
        self.assertTrue(ap.retry_wait('2026-12-18T14:00', now + timedelta(minutes=19), st))
        self.assertFalse(ap.retry_wait('2026-12-18T14:00', now + timedelta(minutes=20), st))
        ap.mark_slot('2026-12-18T14:00', self.state)
        r2 = ap.release_slot_for_retry('2026-12-18T14:00', now, 'x', {'max_per_slot': 1}, self.state)
        self.assertFalse(r2['released'])
        self.assertIn('2026-12-18T14:00', ap.read_state(self.state)['slots_done'])
        r3 = ap.release_slot_for_retry('2026-12-17T18:00', now, 'x', None, self.state)
        self.assertFalse(r3['released'])


class TestHardwareRetryInAutopilot(ta.AutopilotEnv):
    def setUp(self):
        super().setUp()
        local = self.now.astimezone(ta.TSI)
        if (local + timedelta(minutes=60)).date() != local.date():
            self.skipTest('TSI gun sinirina yakin; ayni gun senaryosu kurulamaz')
        self.slot = local.strftime('%Y-%m-%dT%H:00')
        self.policy['schedule']['hours_tsi'] = [local.strftime('%H:00')]

    def at(self, minutes):
        return lambda: self.now + timedelta(minutes=minutes)

    def stopping_produce(self, mon):
        def produce(job, excluded, server):
            def prepare():
                mon.state = 'stop'
                mon.policy.reason = hw_guard.MEMORY_STOP_REASON
                raise hw_guard.ThermalStop('alt surec durduruldu')
            return auto.produce_job(job, excluded, server, steps_override=[('prepare', prepare)])
        return produce

    def test_memory_stop_slot_is_retried_after_cooldown(self):
        mon = ta.FakeMonitor()
        code = auto.autopilot(yt=FakeYT(), comfy=self.comfy(), scheduled=True, produce=self.stopping_produce(mon),
                              hw_check=self.hw(monitor=mon), online=lambda: True, now=self.at(0))
        self.assertEqual(code, 7)
        st = ap.read_state()
        self.assertNotIn(self.slot, st.get('slots_done') or [])
        self.assertEqual(st['slot_retries'][self.slot]['count'], 1)
        self.assertIn('yeniden denenecek', auto.LAST_RUN.read_text())
        # next wake inside the cooldown: nothing starts
        yt = FakeYT()
        self.comfy_calls.clear()
        self.assertEqual(self.run_ap(yt, scheduled=True, now=self.at(5)), 0)
        self.assertEqual((len(yt.inserts), self.comfy_calls), (0, []))
        # after the cooldown the slot runs again (start check + monitor still applied) and produces
        self.assertEqual(self.run_ap(yt, scheduled=True, now=self.at(25)), 0)
        self.assertEqual(len(yt.inserts), 1)
        self.assertIn(self.slot, ap.read_state()['slots_done'])
        self.assertEqual(self.run_ap(yt, scheduled=True, now=self.at(50)), 0)  # done: not run a third time
        self.assertEqual(len(yt.inserts), 1)

    def test_retries_are_limited(self):
        for i, minute in enumerate((0, 21, 42)):
            mon = ta.FakeMonitor()
            code = auto.autopilot(yt=FakeYT(), comfy=self.comfy(), scheduled=True, produce=self.stopping_produce(mon),
                                  hw_check=self.hw(monitor=mon), online=lambda: True, now=self.at(minute))
            self.assertEqual(code, 7, i)
        st = ap.read_state()
        self.assertEqual(st['slot_retries'][self.slot]['count'], ap.HW_RETRY_DEFAULTS['max_per_slot'])
        self.assertIn(self.slot, st['slots_done'])  # third stop: no more retries
        self.assertIn('yeniden denenmeyecek', auto.LAST_RUN.read_text())

    def test_memory_start_failure_releases_slot(self):
        hw = self.hw()
        hw['check_start'] = lambda: {'ok': False, 'problems': ['Bos RAM 800 MB < baslatma siniri 2500 MB'], 'samples': []}
        self.assertEqual(self.run_ap(FakeYT(), scheduled=True, hw=hw, now=self.at(0)), 7)
        self.assertNotIn(self.slot, ap.read_state().get('slots_done') or [])
        self.assertEqual(self.comfy_calls, [])

    def test_content_failure_still_consumes_slot(self):
        def produce(job, excluded, server):
            def prepare():
                raise RuntimeError('icerik hatasi')
            return auto.produce_job(job, excluded, server, steps_override=[('prepare', prepare)])
        auto.autopilot(yt=FakeYT(), comfy=self.comfy(), scheduled=True, produce=produce, hw_check=self.hw(),
                       online=lambda: True, now=self.at(0))
        st = ap.read_state()
        self.assertIn(self.slot, st['slots_done'])
        self.assertFalse(st.get('slot_retries'))


if __name__ == '__main__':
    unittest.main()
