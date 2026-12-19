"""Data inventory (policy gate), cleaning/EDA, leakage-safe multi-algorithm benchmark, heavy-work lock, feedback ledger.
Synthetic data only; nothing here reads real YouTube data or reaches the network."""
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from _helpers import ROOT, load

import autopilot as ap  # noqa: E402

inv = load('dm_inventory_t', 'src/32_dm_inventory.py')
bench = load('dm_bench_t', 'src/33_dm_benchmark.py')
ledger = load('fb_ledger_t', 'src/34_feedback_ledger.py')
dec = load('dec_engine_t', 'src/27_decision_engine.py')
dm = bench.dm


class TestInventory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_policy_matrix_blocks_derived_uses_without_permission(self):
        reg = {'policy': {'derived_metrics_allowed': False}, 'blocked': [], 'sources': []}
        pol = inv.policy_status(reg)
        self.assertFalse(pol['derived_metrics_allowed'])
        allowed = {m['amac']: m['izinli'] for m in pol['matrix']}
        self.assertTrue(allowed['quality_check'])
        self.assertFalse(allowed['derived'])
        reg['policy']['derived_metrics_allowed'] = True
        self.assertTrue(all(m['izinli'] for m in inv.policy_status(reg)['matrix']))

    def test_quality_stats_and_gate(self):
        p = self.d / 'x.csv'
        p.write_text('video_id,published_at,collected_at,view_count\na,2026-12-01T00:00:00Z,2026-12-15T00:00:00Z,5\n'
                     'a,2026-12-02T00:00:00Z,2026-12-15T00:00:00Z,\nb,,2026-12-15T00:00:00Z,7\n', encoding='utf-8')
        q = inv.csv_quality(p)
        self.assertEqual((q['rows'], q['duplicate_keys'], q['unique_keys']), (3, 1, 2))
        self.assertEqual(q['missing'], {'published_at': 1, 'view_count': 1})
        reg = {'policy': {}, 'blocked': [], 'sources': []}
        with self.assertRaises(inv.DataSourceError):  # unregistered file under data/ is never read
            inv.csv_quality(ROOT / 'data' / 'not_registered.csv', registry=reg)

    def test_legacy_files_listed_without_reading(self):
        root = self.d
        (root / 'data' / 'raw').mkdir(parents=True)
        (root / 'data' / 'raw' / 'old.csv').write_text('secret,content\n')
        reg = {'blocked': [{'pattern': 'data/raw/*', 'status': 'expired_legacy_api_data', 'reason': 'r'}], 'sources': []}
        out = inv.legacy_sources(root, reg)
        self.assertEqual(len(out), 1)
        self.assertFalse(out[0]['content_read'])
        self.assertEqual(out[0]['allowed_uses'], [])
        self.assertNotIn('secret', json.dumps(out))

    def test_collector_read_only_and_horizon_reachability(self):
        db = self.d / 'c.sqlite'
        conn = sqlite3.connect(db)
        conn.executescript("""
            create table videos(video_id text, channel_id text, published_at text, discovered_at text, topic text, title text);
            create table video_snapshots(video_id text, horizon text, run_id text, measured_at text, status text, view_count int);
            create table runs(run_id text, started_at text, status text, quality_json text);
            insert into videos values('v1','c1','2026-12-14T00:00:00Z','2026-12-15T00:00:00Z','Space','t');
            insert into videos values('v2','c2','2026-12-18T12:00:00Z','2026-12-18T13:00:00Z','Space','t');
            insert into video_snapshots values('v1','h24','r1','2026-12-15T00:00:00Z','ok',5);
            insert into runs values('r1','2026-12-15T00:00:00Z','ok','{}');
            insert into runs values('r2','2026-12-15T12:00:00Z','ok','{}');""")
        conn.commit()
        conn.close()
        before = db.read_bytes()
        c = inv.collector_quality(db, self.d / 'none.json')
        self.assertEqual(db.read_bytes(), before)  # never written
        self.assertEqual(c['videos']['rows'], 2)
        self.assertEqual(c['horizon_reachable_by_collection_end']['h168'], 0)  # 14 Dec + 7 d > 18 Dec
        self.assertEqual(c['horizon_reachable_by_collection_end']['h72'], 1)
        self.assertEqual(c['horizon_reachable_by_collection_end']['h24'], 1)
        self.assertEqual(c['runs']['gaps_hours'], [12.0])


class TestBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = bench.make_synthetic_dirty(1600, seed=0)
        cls.raw = raw
        cls.cleaned, cls.log = bench.clean(raw, 'h24')
        cls.report, cls.fitted, cls.cal = bench.run_benchmark(cls.cleaned, 'h24', (0,), None, log=lambda m: None)

    def test_cleaning_counts_every_removal(self):
        steps = {s['step']: s for s in self.log}
        self.assertEqual(steps['tekrarlanan video_id (ilk kayit tutulur)']['removed'], 32)  # 2 % injected duplicates
        self.assertEqual(self.log[-1]['rows'], len(self.cleaned))
        self.assertEqual(self.log[0]['rows'] - sum(s.get('removed', 0) for s in self.log), len(self.cleaned))
        self.assertTrue(self.cleaned['video_id'].is_unique)
        self.assertTrue(self.cleaned['duration_seconds'].between(1, 180).all())
        self.assertTrue((self.cleaned['h24_views'] >= 0).all())

    def test_at_least_five_algorithms_plus_baselines_with_all_metrics(self):
        r = self.report
        learned = [m for m in r['classification'] if m not in ('dummy_prior', 'topic_rate_baseline')]
        self.assertGreaterEqual(len(learned), 5)
        self.assertIn('dummy_prior', r['classification'])
        self.assertIn('topic_rate_baseline', r['classification'])
        for name, runs in r['classification'].items():
            t = runs[0]['test']
            for k in ('accuracy', 'balanced_accuracy', 'precision', 'recall', 'macro_f1', 'roc_auc', 'pr_auc', 'mcc'):
                self.assertIn(k, t, (name, k))
            self.assertEqual(np.array(t['confusion_matrix']).sum(), r['split']['test'])
        reg = [m for m in r['regression'] if m != 'dummy_mean']
        self.assertGreaterEqual(len(reg), 5)
        for runs in r['regression'].values():
            self.assertEqual(set(runs[0]['test']) - {'n'}, {'mae', 'rmse', 'r2'})
        self.assertEqual(r['data_origin'], 'synthetic')
        self.assertIn('SENTETIK', r['WARNING'])

    def test_no_leakage_by_construction(self):
        data, _ = bench.prepare_parts(self.cleaned, 'h24')
        ids = [set(self.cleaned.loc[X.index, 'video_id']) for X, _, _ in data.values()]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        tr, va, te = (data[k][0]['published_at'] for k in ('train', 'val', 'test'))
        self.assertLessEqual(tr.max() + np.timedelta64(24, 'h'), va.min())  # embargo = horizon
        self.assertLessEqual(va.max() + np.timedelta64(24, 'h'), te.min())
        feats = dm.NUMERIC + dm.CATEGORICAL + [dm.TEXT]
        self.assertTrue(dm.leakage_check(feats))
        self.assertFalse([c for c in feats if 'view' in c or 'like' in c or 'comment' in c])
        dup = self.cleaned.copy()
        dup.loc[len(dup) - 1, 'video_id'] = dup.loc[0, 'video_id']  # same video in train and test
        with self.assertRaises(dm.LeakageError):
            bench.prepare_parts(dup, 'h24')

    def test_selection_uses_validation_and_threshold_from_validation(self):
        r = self.report
        sel = r['selected_model']
        best_val = max((m for m in r['classification'] if m not in ('dummy_prior', 'topic_rate_baseline')),
                       key=lambda m: r['classification'][m][0]['val_pr_auc'])
        self.assertEqual(sel, best_val)
        run = r['classification'][sel][0]
        self.assertEqual(run['val']['threshold'], run['test']['threshold'])

    def test_acceptance_never_passes_synthetic(self):
        ok, reasons = dec.acceptance(self.report)
        self.assertFalse(ok)
        self.assertTrue(any('synthetic' in x for x in reasons))

    def test_negative_control_does_not_beat_baseline(self):
        raw = bench.make_synthetic_dirty(1600, seed=3, signal=0.0)
        cleaned, _ = bench.clean(raw, 'h24')
        rep, _, _ = bench.run_benchmark(cleaned, 'h24', (0,), None, log=lambda m: None)
        self.assertFalse(rep['verdict']['beats_baselines_classification'])

    def test_outputs_and_eda_written(self):
        with tempfile.TemporaryDirectory() as d:
            bench.write_outputs(self.report, Path(d))
            e = bench.eda(self.raw, self.cleaned, self.log, 'h24', Path(d) / 'eda')
            self.assertTrue((Path(d) / 'classification_table.csv').is_file())
            self.assertIn('Metrige gore en iyi', (Path(d) / 'README.md').read_text(encoding='utf-8'))
            self.assertEqual(e['rows_before'], len(self.raw))
            self.assertEqual(e['rows_after'], len(self.cleaned))
            self.assertIn('class_balance', e)
            self.assertIn('spearman_with_log_target', e)

    def test_prospective_refused_without_permission(self):
        with tempfile.TemporaryDirectory() as d:
            csvp = Path(d) / 'e.csv'
            csvp.write_text('video_id\nx\n')
            (Path(d) / 'e.manifest.json').write_text(json.dumps({'derived_metrics_allowed': False}))
            with self.assertRaises(dm.ComplianceError):
                dm.load_prospective(csvp, Path(d) / 'e.manifest.json')


class TestHeavyWorkLock(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = ap.LOCK
        ap.LOCK = Path(self.tmp.name) / 'autopilot.lock'

    def tearDown(self):
        ap.LOCK = self.saved
        self.tmp.cleanup()

    def test_heavy_work_and_production_exclude_each_other(self):
        self.assertIsNone(ap.heavy_busy())
        with bench.HeavyWork(what='test'):
            info = ap.heavy_busy()
            self.assertEqual(info['heavy_work'], 'test')
        self.assertIsNone(ap.heavy_busy())
        stale = ap.LOCK.with_name('heavy_work.lock')
        stale.write_text(json.dumps({'pid': os.getpid(), 'started_at': '2026-12-01T00:00:00+00:00'}))
        self.assertIsNone(ap.heavy_busy())  # older than HEAVY_MAX_HOURS: never blocks production
        stale.rename(stale.with_name('old_heavy'))
        ap.LOCK.write_text(json.dumps({'pid': os.getpid(), 'started_at': 'x'}))
        with self.assertRaises(ap.AutopilotStop):
            with bench.HeavyWork():
                pass


class TestFeedbackLedger(unittest.TestCase):
    def test_private_uploads_are_never_labels(self):
        with tempfile.TemporaryDirectory() as d:
            j = Path(d) / 'jobs' / 'j1'
            j.mkdir(parents=True)
            (j / 'job.json').write_text(json.dumps({
                'job_id': 'j1', 'status': 'uploaded', 'topic': 'Earthquakes', 'privacy': 'private', 'mode': 'autonomous_private',
                'steps': [{'step': 'images', 'status': 'ok', 'seconds': 100.0}],
                'upload': {'video_id': 'vid1', 'uploaded_at': '2026-12-17T11:29:58Z', 'privacy': 'private'}}))
            (j / 'video_script_draft.json').write_text(json.dumps({'decision': {'decision_type': 'heuristic_exploration',
                                                                                 'duration_band': '16-30'}}))
            (j / 'motion_render_report.json').write_text(json.dumps({'duration_seconds': 21.6, 'scene_count': 6}))
            (j / 'scene_visual_plan.json').write_text(json.dumps({'scenes': [{'engine': 'ltx'}, {'engine': 'procedural'}]}))
            (Path(d) / 'jobs' / 'j2').mkdir()
            (Path(d) / 'jobs' / 'j2' / 'job.json').write_text(json.dumps({'job_id': 'j2', 'status': 'failed'}))
            cfg = Path(d) / 'decision.json'
            cfg.write_text(json.dumps({'own_channel_feedback_allowed': True}))
            rows, summary, outcomes = ledger.build(Path(d) / 'jobs', cfg, Path(d) / 'none.csv')
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertEqual((r['video_id'], r['duration_band_actual'], r['label_eligible'], r['success']),
                             ('vid1', '16-30', False, None))
            self.assertFalse(r['performance_signal'])
            self.assertIsNone(r['model_version'])
            self.assertEqual(r['format']['scene_engines'], {'ltx': 1, 'procedural': 1})
            ledger.write(rows, summary, outcomes, Path(d) / 'out')
            counts, total = dec.own_outcome_counts([('Earthquakes', '16-30')], Path(d) / 'out' / 'own_outcomes.json')
            self.assertEqual(total, 0)  # private views never feed the bandit


if __name__ == '__main__':
    unittest.main()
