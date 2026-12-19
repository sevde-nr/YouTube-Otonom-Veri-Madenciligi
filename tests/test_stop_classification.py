"""RAM safety stops are reported as memory stops (status stopped_memory, stop_code memory, notify 'bellek'),
not as temperature; thermal stops keep their old classification. Exit code 7 (hardware safety) for both."""
import json
import unittest

import test_autopilot as ta  # module import only: its TestCase classes are not collected here

auto, hw_guard, FakeYT = ta.auto, ta.hw_guard, ta.FakeYT


class TestStopKind(unittest.TestCase):
    def test_reasons(self):
        for r in (hw_guard.MEMORY_STOP_REASON, 'RAM sensoru okunamadi; uretim baslatilmaz',
                  'Bos RAM 800 MB < baslatma siniri 2500 MB', 'Donanim guvenligi: Kritik RAM yetersizligi'):
            self.assertEqual(hw_guard.stop_kind(r), 'memory', r)
        for r in ('GPU 91 C >= acil durdurma 90 C', 'sogutma 120 sn icinde tamamlanmadi', 'sensor uzun sure okunamadi',
                  'GPU sicakligi okunamiyor', 'Termal bekleme suresi asildi.', '', None,
                  'GPU baska bir is tarafindan mesgul (kullanim >= %90, 3 ornek)'):
            self.assertEqual(hw_guard.stop_kind(r), 'thermal', r)


class TestMemoryStopInAutopilot(ta.AutopilotEnv):
    def test_memory_stop_is_not_reported_as_temperature(self):
        mon = ta.FakeMonitor()

        def produce(job, excluded, server):
            def prepare():
                mon.state = 'stop'
                mon.policy.reason = hw_guard.MEMORY_STOP_REASON
                raise hw_guard.ThermalStop('alt surec durduruldu')
            return auto.produce_job(job, excluded, server, steps_override=[('prepare', prepare)])
        code = auto.autopilot(yt=FakeYT(), comfy=self.comfy(), count=2, produce=produce,
                              hw_check=self.hw(monitor=mon), online=lambda: True)
        self.assertEqual(code, 7)
        self.assertEqual(self.comfy_calls, ['start', 'shutdown'])
        jobs = auto.list_jobs()
        self.assertEqual([j['status'] for j in jobs], ['stopped_memory'])
        self.assertEqual(jobs[0]['failure']['category'], 'memory')
        text = auto.LAST_RUN.read_text()
        self.assertIn('donanim guvenligi (bellek)', text)
        attention = auto.ATTENTION.read_text()
        self.assertIn('bellek', attention)
        self.assertNotIn('sicaklik', attention)

    def test_ram_only_start_problem_is_memory_start(self):
        hw = self.hw()
        hw['check_start'] = lambda: {'ok': False, 'problems': ['Bos RAM 800 MB < baslatma siniri 2500 MB'], 'samples': []}
        self.assertEqual(self.run_ap(FakeYT(), count=1, hw=hw), 7)
        reports = [json.loads(p.read_text(encoding='utf-8')) for p in (auto.AUTO / 'runs').glob('autopilot_*.json')]
        self.assertEqual([r.get('stop_code') for r in reports], ['memory_start'])
        self.assertEqual(self.comfy_calls, [])
        self.assertEqual(auto.list_jobs(), [])


if __name__ == '__main__':
    unittest.main()
