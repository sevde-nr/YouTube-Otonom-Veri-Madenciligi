"""Streamlit dashboard: read-only guarantees (static), secret-path refusal, synthetic labelling,
loaders on fixtures and on the real project outputs. Streamlit itself is not needed for these tests."""
import ast
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'app'
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location('dashboard_data_t', APP / 'dashboard_data.py')
dd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dd)

BANNED_MODULES = {'subprocess', 'socket', 'requests', 'urllib', 'http', 'shutil', 'os', 'googleapiclient', 'multiprocessing'}
BANNED_CALLS = {'write_text', 'write_bytes', 'unlink', 'rmdir', 'rmtree', 'rename', 'mkdir', 'touch', 'remove',
                'system', 'Popen', 'run', 'button', 'file_uploader', 'form', 'form_submit_button', 'download_button'}


def _names(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    mods, calls = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split('.')[0])
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', '')
            calls.add(name)
            if name == 'open':
                modes = [a.value for a in node.args[1:2] if isinstance(a, ast.Constant)]
                modes += [k.value.value for k in node.keywords if k.arg == 'mode' and isinstance(k.value, ast.Constant)]
                if any(set(str(m)) & set('wax+') for m in modes):
                    calls.add('open_write')
    return mods, calls


class TestDashboardReadOnly(unittest.TestCase):
    def test_no_side_effect_code(self):
        for f in (APP / 'streamlit_app.py', APP / 'dashboard_data.py'):
            mods, calls = _names(f)
            self.assertFalse(mods & BANNED_MODULES, (f.name, mods & BANNED_MODULES))
            self.assertFalse(calls & BANNED_CALLS, (f.name, calls & BANNED_CALLS))
            self.assertNotIn('open_write', calls, f.name)

    def test_secret_and_outside_paths_refused(self):
        self.assertIsNone(dd.safe_path(ROOT / 'secrets' / 'youtube_oauth_client.json'))
        self.assertIsNone(dd.safe_path(ROOT / '.env'))
        self.assertIsNone(dd.safe_path(ROOT / 'outputs' / 'oauth_token.json'))
        self.assertIsNone(dd.safe_path(ROOT.parent / 'x.json'))
        self.assertIsNotNone(dd.safe_path(ROOT / 'outputs' / 'jobs'))
        self.assertIsNone(dd.read_json(ROOT / 'secrets' / 'x.json'))


class TestDashboardLoaders(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        o = self.root / 'outputs'
        real = o / 'experiments' / 'real_dm_20261217T140930Z'
        (real / 'figures').mkdir(parents=True)
        (real / 'figures' / 'eda_a.png').write_bytes(b'x')
        (real / 'figures' / 'roc_pr.png').write_bytes(b'x')
        (real / 'meta.json').write_text(json.dumps({'data_origin': 'prospective_academic', 'expires_at': '2027-01-14'}))
        (real / 'step_group.json').write_text(json.dumps({'feature_sets': {'content_only': {'summary_test': {
            'classification': {'logreg': {'pr_auc': {'mean': 0.796, 'sd': 0.023}, 'prevalence': {'mean': .5, 'sd': 0}}},
            'regression_log': {'ridge': {'mae': {'mean': 1.2, 'sd': 0.1}, 'prevalence': {'mean': 1, 'sd': 0}}}}}}}))
        syn = o / 'experiments' / 'synthetic_20261215T184538Z_s7'
        syn.mkdir(parents=True)
        (syn / 'meta.json').write_text(json.dumps({'data_origin': 'synthetic'}))
        runs = o / 'automation' / 'runs'
        runs.mkdir(parents=True)
        (runs / 'autopilot_20261218T110002Z_abc.json').write_text(json.dumps({'result': 'x', 'stop_code': 'memory'}))
        (runs / 'autopilot_20261218T110002Z_abc_hw.csv').write_text('t_seconds,gpu_temp_c,ram_available_mb\n0,50,358\n')
        job = o / 'jobs' / '20261218-140020-v1'
        job.mkdir(parents=True)
        (job / 'job.json').write_text(json.dumps({'job_id': '20261218-140020-v1', 'status': 'stopped_memory',
                                                  'failure': {'step': 'images', 'category': 'memory'}}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_experiments_label_synthetic(self):
        self.assertEqual([e['name'] for e in dd.experiments(self.root)], ['real_dm_20261217T140930Z'])
        both = dd.experiments(self.root, include_synthetic=True)
        self.assertEqual({e['name']: e['synthetic'] for e in both},
                         {'real_dm_20261217T140930Z': False, 'synthetic_20261215T184538Z_s7': True})

    def test_comparison_and_figures(self):
        exp = dd.experiments(self.root)[0]['path']
        step = json.loads((exp / 'step_group.json').read_text())
        self.assertEqual(dd.comparison_rows(step), [{'feature_set': 'content_only', 'model': 'logreg',
                                                     'pr_auc': '0.796 ± 0.023'}])
        self.assertEqual(dd.comparison_rows(step, 'regression_log')[0]['mae'], '1.200 ± 0.100')
        self.assertEqual([f.name for f in dd.figures(exp, 'eda_', self.root)], ['eda_a.png'])

    def test_runs_jobs_and_missing_feedback(self):
        runs = dd.run_reports(self.root)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]['stop_code'], 'memory')
        self.assertEqual(dd.hw_timeline(runs[0]['hw_csv'], self.root)[0]['ram_available_mb'], 358.0)
        j = dd.jobs(self.root)[0]
        self.assertEqual((j['status'], j['failure_category'], j['mp4']), ('stopped_memory', 'memory', None))
        fb = dd.feedback(self.root)
        self.assertEqual((fb['summary'], fb['rows'], fb['training_candidates']), (None, [], []))
        self.assertIsNone(dd.collector_counts(self.root))


class TestDashboardOnRealOutputs(unittest.TestCase):
    def test_loaders_run_on_project(self):
        dd.experiments(include_synthetic=True)
        dd.jobs()
        dd.decision_reports()
        dd.run_reports()
        dd.automation_status()
        dd.feedback()
        self.assertIn('learned_mode', dd.decision_config())
        self.assertIsNotNone(dd.git_head())


if __name__ == '__main__':
    unittest.main()
