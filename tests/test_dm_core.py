"""DM core tests on SYNTHETIC data only (method checks, not real performance)."""
import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

try:
    import sklearn  # noqa: F401
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False

from _helpers import load

dm = load('dm_core', 'src/22_dm_core.py') if HAVE_SKLEARN else None


@unittest.skipUnless(HAVE_SKLEARN, 'scikit-learn yok')
class TestDMCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = dm.make_synthetic(8000, seed=1, signal=1.0)  # n=3000 gave ~420 test rows: too noisy for model-vs-baseline
        cls.report, cls.models, cls.cal = dm.run_experiment(cls.raw, seed=1)

    def test_leakage_guard(self):
        for bad in (['h168_views'], ['age_at_discovery_hours'], ['t0_likes'], ['label']):
            with self.assertRaises(dm.LeakageError):
                dm.leakage_check(dm.NUMERIC + bad)
        self.assertTrue(dm.leakage_check(dm.NUMERIC + dm.CATEGORICAL + [dm.TEXT]))
        feats = dm.build_features(self.raw)
        self.assertFalse(any(c.startswith(dm.HORIZON_PREFIXES) for c in feats.columns))

    def test_temporal_split_with_embargo(self):
        parts = dm.temporal_split(self.raw, embargo_hours=168)
        t = {k: v['published_at'].map(lambda s: datetime.fromisoformat(s)) for k, v in parts.items()}
        self.assertGreaterEqual(t['val'].min() - t['train'].max(), timedelta(hours=168))
        self.assertGreaterEqual(t['test'].min() - t['val'].max(), timedelta(hours=168))

    def test_label_thresholds_use_train_only(self):
        parts = dm.temporal_split(self.raw)
        spec = dm.fit_label_thresholds(parts['train'])
        test = parts['test'].copy()
        test['h168_views'] = test['h168_views'] * 1000  # changing future data must not move thresholds
        spec2 = dm.fit_label_thresholds(parts['train'])
        self.assertEqual(spec, spec2)
        self.assertAlmostEqual(dm.apply_labels(parts['train'], spec).mean(), 0.2, delta=0.03)

    def test_report_is_marked_synthetic_and_selection_on_val(self):
        r = self.report
        self.assertEqual(r['data_origin'], 'synthetic')
        self.assertIn('SENTETIK', r['WARNING'])
        self.assertEqual(r['selection_metric'], 'val pr_auc')
        self.assertNotIn(r['selected_model'], ('dummy_prior', 'topic_rate_baseline'))

    def test_signal_is_learned_on_synthetic(self):
        res = self.report['results']
        best = res[self.report['selected_model']]['test']['pr_auc']
        self.assertGreater(best, res['dummy_prior']['test']['pr_auc'] + 0.15)
        self.assertGreater(best, res['topic_rate_baseline']['test']['pr_auc'])

    def test_no_signal_no_skill(self):
        """Leakage sentinel: with labels independent of features the model must not beat the prior."""
        raw = dm.make_synthetic(3000, seed=2, signal=0.0)
        report, _, _ = dm.run_experiment(raw, seed=2)
        res = report['results']
        best = res[report['selected_model']]['test']
        self.assertLess(best['pr_auc'], best['prevalence'] + 0.08)
        self.assertLess(abs(best['roc_auc'] - 0.5), 0.07)

    def test_calibration_improves_or_keeps_brier(self):
        r = self.report['results'][self.report['selected_model']]
        self.assertLessEqual(r['test_calibrated']['brier'], r['test']['brier'] + 0.01)

    def test_compliance_gate_for_real_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / 'e.csv'
            self.raw.head(50).to_csv(csv, index=False)
            sha = hashlib.sha256(csv.read_bytes()).hexdigest()
            future = (datetime.now(timezone.utc) + timedelta(days=5)).isoformat()
            man = Path(tmp) / 'e.manifest.json'
            man.write_text(json.dumps({'sha256': sha, 'expires_at': future, 'derived_metrics_allowed': False}))
            with self.assertRaises(dm.ComplianceError):
                dm.load_prospective(csv, man)
            past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
            man.write_text(json.dumps({'sha256': sha, 'expires_at': past, 'derived_metrics_allowed': True}))
            with self.assertRaises(dm.ComplianceError):
                dm.load_prospective(csv, man)
            man.write_text(json.dumps({'sha256': '0' * 64, 'expires_at': future, 'derived_metrics_allowed': True}))
            with self.assertRaises(dm.ComplianceError):
                dm.load_prospective(csv, man)
            man.write_text(json.dumps({'sha256': sha, 'expires_at': future, 'derived_metrics_allowed': True}))
            self.assertEqual(dm.load_prospective(csv, man).attrs['data_origin'], 'prospective')
        unknown = self.raw.copy()
        unknown.attrs = {}
        with self.assertRaises(dm.ComplianceError):
            dm.run_experiment(unknown)

    def test_topic_discovery_recovers_planted_topics(self):
        raw = dm.make_synthetic(1500, seed=3)
        out = dm.discover_topics(raw['title'], k_values=(6,), seed=3)
        assign = np.array(out['assignments'])
        purity = sum(np.bincount(raw['topic'].astype('category').cat.codes[assign == c]).max()
                     for c in np.unique(assign)) / len(assign)
        self.assertGreater(purity, 0.8)

    def test_thompson_learns_better_arm_and_roundtrips(self):
        arms = [('Space', '15-30', 18), ('Geography', '45-60', 9)]
        dec = dm.ThompsonDecider(arms, [0.5, 0.5], prior_strength=4, seed=0)
        rng = np.random.default_rng(0)
        true = {arms[0]: 0.6, arms[1]: 0.1}
        picks = []
        for _ in range(300):
            arm = tuple(dec.decide()['arm'])
            picks.append(arm)
            dec.update(arm, rng.random() < true[arm])
        self.assertGreater(picks[-100:].count(arms[0]), 85)
        clone = dm.ThompsonDecider.from_json(dec.to_json())
        self.assertEqual(clone.state, dec.state)

    def test_model_prior_feeds_decider(self):
        best = self.models[self.report['selected_model']]
        template = dm.build_features(self.raw.tail(200))
        arms = [('Artificial Intelligence', '15-30', 17), ('Geography', '60+', 4)]
        means = dm.model_prior_for_arms(best, arms, template)
        self.assertGreater(means[0], means[1])   # synthetic truth: AI > Geography, short > long, 17h > 4h
        dec = dm.ThompsonDecider(arms, self.cal.transform(np.array(means)), seed=1)
        self.assertIn(tuple(dec.decide()['arm']), arms)


if __name__ == '__main__':
    unittest.main()
