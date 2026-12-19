"""Decision engine: evidence labels, rotation without repetition, acceptance test, promotion gates."""
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from _helpers import load

engine = load('t_decision', 'src/27_decision_engine.py')
dm = load('t_dm_for_decision', 'src/22_dm_core.py')
TOPICS = ['Technology', 'Space', 'Science']
CFG = {'topics': None, 'duration_bands': ['16-30', '31-45'], 'model_prior_strength': 10,
       'own_channel_feedback_allowed': False, 'min_own_outcomes': 4}
NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
BLOCKED = {'policy': {'derived_metrics_allowed': False}}
ALLOWED = {'policy': {'derived_metrics_allowed': True}}


def report(origin='prospective', lo=0.40, dummy=0.20, base=0.30, n=1000, prev=0.2, brier=0.10):
    return {'data_origin': origin, 'selected_model': 'logreg', 'results': {
        'logreg': {'test': {'pr_auc': 0.5, 'pr_auc_ci95_channel_bootstrap': [lo, 0.6], 'n': n, 'prevalence': prev},
                   'test_calibrated': {'brier': brier}},
        'dummy_prior': {'test': {'pr_auc': dummy, 'brier': 0.16}},
        'topic_rate_baseline': {'test': {'pr_auc': base}}}}


class TestHeuristicDecision(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def decide(self, **kw):
        kw.setdefault('approved_dir', self.root / 'none')
        kw.setdefault('own_path', self.root / 'none.json')
        kw.setdefault('registry', BLOCKED)
        return engine.decide(TOPICS, kw.pop('cfg', CFG), now=kw.pop('now', NOW), **kw)

    def test_no_evidence_is_labelled_heuristic_and_insufficient(self):
        d = self.decide(log_rows=[])
        self.assertEqual(d['decision_type'], 'heuristic_exploration')
        self.assertFalse(d['learned'])
        self.assertTrue(d['insufficient_evidence'])
        self.assertFalse(d['llm_used'])
        self.assertEqual({s['source'] for s in d['sources_not_used']}, {'learned_model', 'own_channel_bandit'})

    def test_rotation_covers_every_arm_before_repeating(self):
        rows, seen = [], []
        for i in range(6):
            d = self.decide(log_rows=rows, now=NOW + timedelta(hours=i))
            seen.append((d['topic'], d['duration_band']))
            rows.append({'topic': d['topic'], 'duration_band': d['duration_band'], 'created_at_utc': d['created_at_utc']})
        self.assertEqual(len(set(seen)), 6)
        d = self.decide(log_rows=rows, now=NOW + timedelta(hours=7))
        self.assertEqual((d['topic'], d['duration_band']), seen[0])  # oldest arm comes back first

    def test_manual_override_is_recorded(self):
        d = self.decide(log_rows=[], manual_topic='Space')
        self.assertEqual((d['decision_type'], d['topic']), ('manual_override', 'Space'))
        with self.assertRaises(ValueError):
            self.decide(log_rows=[], manual_topic='Cooking')

    def test_own_channel_bandit_needs_flag_and_enough_outcomes(self):
        own = self.root / 'own.json'
        own.write_text(json.dumps([{'topic': 'Space', 'duration_band': '16-30', 'success': True}] * 3 +
                                  [{'topic': 'Science', 'duration_band': '31-45', 'success': False}] * 2))
        self.assertEqual(self.decide(log_rows=[], own_path=own)['decision_type'], 'heuristic_exploration')
        cfg = dict(CFG, own_channel_feedback_allowed=True)
        d = self.decide(log_rows=[], own_path=own, cfg=cfg)
        self.assertEqual(d['decision_type'], 'own_channel_bandit')
        self.assertEqual(d['evidence']['own_outcomes'], 5)

    def test_outputs_feed_script_generator_format(self):
        d = self.decide(log_rows=[])
        path = engine.write_outputs(d, self.root / 'out')
        strategy = json.loads(path.read_text())
        self.assertEqual(strategy['duration_band_seconds'], d['duration_band'])
        self.assertEqual(len(engine.read_log(self.root / 'out' / 'decision_log.jsonl')), 1)


class TestAcceptanceAndPromotion(unittest.TestCase):
    def test_acceptance_rules(self):
        self.assertTrue(engine.acceptance(report())[0])
        self.assertFalse(engine.acceptance(report(origin='synthetic'))[0])
        self.assertFalse(engine.acceptance(report(lo=0.29))[0])          # CI overlaps best baseline
        self.assertFalse(engine.acceptance(report(n=100, prev=0.2))[0])   # 20 positives < 30
        self.assertFalse(engine.acceptance(report(brier=0.2))[0])         # worse calibrated than dummy

    def test_synthetic_experiment_never_promoted(self):
        raw = dm.make_synthetic(3000, seed=1, signal=1.5)
        rep, fitted, cal = dm.run_experiment(raw, seed=1)
        with tempfile.TemporaryDirectory() as d, self.assertRaises(RuntimeError):
            engine.promote(rep, fitted, cal, dm.build_features(raw).head(50), Path(d), registry=ALLOWED)

    def test_learned_path_requires_policy_and_intact_files(self):
        raw = dm.make_synthetic(3000, seed=2, signal=1.5)
        rep, fitted, cal = dm.run_experiment(raw, seed=2)
        rep['data_origin'] = 'prospective'  # simulated: acceptance itself is tested above
        saved = engine.acceptance
        engine.acceptance = lambda r, min_test_positives=30: (True, [])
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                with self.assertRaises(engine.DataSourceError):
                    engine.promote(rep, fitted, cal, dm.build_features(raw).head(50), d / 'm', registry=BLOCKED)
                engine.promote(rep, fitted, cal, dm.build_features(raw).head(50), d / 'm', registry=ALLOWED)
                kw = dict(now=NOW, log_rows=[], approved_dir=d / 'm', own_path=d / 'none.json')
                dec = engine.decide(TOPICS, CFG, registry=ALLOWED, **kw)
                self.assertEqual(dec['decision_type'], 'learned_model')
                self.assertTrue(dec['learned'])
                self.assertEqual(len(dec['evidence']['model_prior']), 6)
                self.assertEqual(engine.decide(TOPICS, CFG, registry=BLOCKED, **kw)['decision_type'],
                                 'heuristic_exploration')
                with (d / 'm' / 'model.joblib').open('ab') as f:
                    f.write(b'tamper')
                dec = engine.decide(TOPICS, CFG, registry=ALLOWED, **kw)
                self.assertEqual(dec['decision_type'], 'heuristic_exploration')
                self.assertIn('hash', json.dumps(dec['sources_not_used'], ensure_ascii=False))
        finally:
            engine.acceptance = saved


class TestPrepareArchive(unittest.TestCase):
    def test_previous_job_is_copied_not_overwritten(self):
        auto = load('t_auto_archive', 'auto_shorts.py')
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            saved = auto.ROOT, auto.DRAFT
            auto.ROOT, auto.DRAFT = root, root / 'outputs' / 'content_generation' / 'video_script_draft.json'
            try:
                self.assertIsNone(auto.archive_previous_job())
                auto.DRAFT.parent.mkdir(parents=True)
                auto.DRAFT.write_text('{"title": "old"}')
                target = auto.archive_previous_job()
                self.assertEqual((target / 'video_script_draft.json').read_text(), '{"title": "old"}')
                self.assertTrue(auto.DRAFT.exists())
            finally:
                auto.ROOT, auto.DRAFT = saved


if __name__ == '__main__':
    unittest.main()
