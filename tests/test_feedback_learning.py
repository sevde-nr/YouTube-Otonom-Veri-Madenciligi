"""Feedback learning (34): decision <-> video link, learned predictions, planned vs actual duration,
h24 labels only from real PUBLIC snapshots, prediction comparison, training-candidate export, no auto-retraining."""
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ledger = load('fb_ledger_learning_t', 'src/34_feedback_ledger.py')
SHA = 'a' * 64
LEARNED = {'decision_type': 'learned_experimental', 'learned': True, 'experimental': True, 'model_reliable': False,
           'planned_duration_seconds': 20.0, 'duration_band': '16-30',
           'evidence': {'p_success': 0.62, 'expected_h24_views': 1936, 'ensemble_sd': 0.05, 'margin_vs_runner_up': 0.01,
                        'planned_duration_seconds': 20.0, 'model_sha256': SHA, 'model_reliable': False}}


def make_job(root, name, decision, privacy='private', video_id='vid1', duration=19.67, status='uploaded'):
    j = Path(root) / 'jobs' / name
    j.mkdir(parents=True)
    (j / 'job.json').write_text(json.dumps({
        'job_id': name, 'status': status, 'topic': 'Ocean Salt', 'title': 't', 'privacy': privacy,
        'mode': 'autonomous_private', 'steps': [{'step': 'images', 'status': 'ok', 'seconds': 10.0}],
        'upload': {'video_id': video_id, 'uploaded_at': '2026-12-17T18:31:18Z', 'privacy': privacy}}))
    (j / 'video_script_draft.json').write_text(json.dumps({'decision': decision}))
    (j / 'motion_render_report.json').write_text(json.dumps({'duration_seconds': duration, 'scene_count': 5}))
    return j


def snapshots(root, rows):
    p = Path(root) / 'snap.csv'
    with open(p, 'w', newline='', encoding='utf-8') as s:
        w = csv.writer(s)
        w.writerow(['snapshot_at_utc', 'channel_id', 'video_id', 'status', 'title', 'published_at', 'duration_iso',
                    'privacy', 'view_count', 'like_count', 'comment_count'])
        w.writerows(rows)
    return p


def cfg(root, **kw):
    p = Path(root) / 'decision.json'
    p.write_text(json.dumps(kw))
    return p


class TestFeedbackLearning(unittest.TestCase):
    def test_learned_private_records_prediction_but_no_label(self):
        with tempfile.TemporaryDirectory() as d:
            make_job(d, 'j1', LEARNED)
            snap = snapshots(d, [['2026-12-18T18:31:00Z', 'c', 'vid1', 'ok', 't', '2026-12-17T18:31:18Z', 'PT20S',
                                  'private', '0', '0', '0']])
            rows, summary, _ = ledger.build(Path(d) / 'jobs', cfg(d, own_channel_feedback_allowed=True), snap)
            r = rows[0]
            self.assertTrue(r['decision_learned'])
            self.assertEqual(r['model_version'], SHA)
            self.assertEqual(r['prediction']['expected_h24_views'], 1936)
            self.assertFalse(r['prediction']['model_reliable'])
            self.assertEqual((r['planned_duration_seconds'], r['duration_delta_seconds'], r['within_hard_max']),
                             (20.0, -0.33, True))
            self.assertEqual((r['label_eligible'], r['success'], r['prediction_comparison'], r['prediction_error']),
                             (False, None, None, None))
            self.assertEqual(ledger.training_candidates(rows), [])
            self.assertEqual(summary['prediction_comparisons'], 0)
            self.assertIsNone(summary['prediction_metrics'])
            self.assertFalse(summary['retraining']['ready_for_manual_retraining'])
            self.assertFalse(summary['retraining']['automatic'])

    def test_public_h24_snapshot_gives_label_and_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            make_job(d, 'j1', LEARNED, privacy='public')
            snap = snapshots(d, [
                ['2026-12-17T23:00:00Z', 'c', 'vid1', 'ok', 't', '2026-12-17T18:31:18Z', 'PT20S', 'public', '300', '1', '0'],
                ['2026-12-18T18:40:00Z', 'c', 'vid1', 'ok', 't', '2026-12-17T18:31:18Z', 'PT20S', 'public', '1200', '5', '1']])
            rows, summary, outcomes = ledger.build(Path(d) / 'jobs', cfg(d, own_channel_feedback_allowed=True), snap)
            r = rows[0]
            self.assertTrue(r['label_eligible'])
            self.assertEqual((r['success'], r['h24']['views']), (1, 1200))
            self.assertAlmostEqual(r['h24']['age_hours'], 24.145, places=2)
            c = r['prediction_comparison']
            self.assertEqual((c['actual_h24_views'], c['actual_success'], c['predicted_class'], c['class_correct']),
                             (1200, 1, 1, True))
            self.assertAlmostEqual(c['brier'], 0.1444, places=4)
            self.assertEqual(summary['prediction_comparisons'], 1)
            cand = ledger.training_candidates(rows)
            self.assertEqual(len(cand), 1)
            self.assertEqual((cand[0]['h24_status'], cand[0]['source'], cand[0]['h24_views']), ('ok', 'own_channel', 1200))
            # training still blocked: no training permission, too few labels
            rt = summary['retraining']
            self.assertFalse(rt['policy_allows'])
            self.assertFalse(rt['ready_for_manual_retraining'])
            self.assertEqual(outcomes[0]['success'], 1)
            ledger.write(rows, summary, outcomes, Path(d) / 'out')
            with open(Path(d) / 'out' / 'own_training_candidates.csv', encoding='utf-8') as s:
                got = list(csv.DictReader(s))
            self.assertEqual(len(got), 1)
            self.assertEqual(list(got[0].keys()), ledger.TRAINING_COLUMNS)

    def test_public_without_h24_window_is_not_labelled(self):
        with tempfile.TemporaryDirectory() as d:
            make_job(d, 'j1', LEARNED, privacy='public')
            snap = snapshots(d, [['2026-12-17T23:31:00Z', 'c', 'vid1', 'ok', 't', '2026-12-17T18:31:18Z', 'PT20S',
                                  'public', '50', '0', '0']])
            rows, _, _ = ledger.build(Path(d) / 'jobs', cfg(d, own_channel_feedback_allowed=True), snap)
            r = rows[0]
            self.assertTrue(r['performance_signal'])
            self.assertEqual((r['label_eligible'], r['success'], r['prediction_comparison']), (False, None, None))

    def test_public_but_feedback_not_allowed_attaches_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            make_job(d, 'j1', LEARNED, privacy='public')
            snap = snapshots(d, [['2026-12-18T18:40:00Z', 'c', 'vid1', 'ok', 't', '2026-12-17T18:31:18Z', 'PT20S',
                                  'public', '1200', '5', '1']])
            rows, summary, _ = ledger.build(Path(d) / 'jobs', cfg(d, own_channel_feedback_allowed=False), snap)
            r = rows[0]
            self.assertEqual((r['measurement'], r['h24'], r['label_eligible']), (None, None, False))
            self.assertIn('own_channel_feedback_allowed=false', summary['retraining']['blocked_by'])

    def test_heuristic_with_learned_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            dec = {'decision_type': 'heuristic_exploration', 'learned': False, 'duration_band': '16-30',
                   'learned_fallback': {'mode': 'learned_experimental', 'reason': 'Egitim verisinde temsil edilen aday yok'}}
            make_job(d, 'j1', dec)
            make_job(d, 'j2', LEARNED, status='failed', video_id='vid2')
            rows, summary, _ = ledger.build(Path(d) / 'jobs', cfg(d), Path(d) / 'none.csv')
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertFalse(r['decision_learned'])
            self.assertIsNone(r['prediction'])
            self.assertIsNone(r['model_version'])
            self.assertEqual(r['learned_fallback']['mode'], 'learned_experimental')
            self.assertIsNone(r['planned_duration_seconds'])
            self.assertEqual((summary['learned_fallbacks'], summary['learned_decisions']), (1, 0))

    def test_ready_only_with_policy_and_enough_labels(self):
        rows = [{'label_eligible': True}] * ledger.MIN_LABELS_FOR_RETRAINING
        self.assertFalse(ledger.retraining_status({'own_channel_feedback_allowed': True}, rows)['ready_for_manual_retraining'])
        ok = ledger.retraining_status({'own_channel_feedback_allowed': True, 'own_channel_training_allowed': True}, rows)
        self.assertTrue(ok['ready_for_manual_retraining'])
        self.assertFalse(ok['automatic'])


if __name__ == '__main__':
    unittest.main()
