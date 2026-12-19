"""Academic real-data DM (37) + learned shadow decision (38): gate, read-only extraction, leakage,
channel/time split, bundle integrity, synthetic labelling, candidate support, shadow never changes production."""
import copy
import json
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _helpers import ROOT, load  # noqa: E402

sys.path.insert(0, str(ROOT / 'src'))
import data_sources  # noqa: E402

RD = load('t_real_dm', 'src/37_real_dm.py')
LD = load('t_learned_decision', 'src/38_learned_decision.py')
DB_REL = 'data/prospective/collector.sqlite'


def registry(academic=False, purposes=('academic_experiment',)):
    pol = {'derived_metrics_allowed': False}
    if academic:
        pol['academic_course_experiment'] = {'enabled': True, 'approved_by': 'test', 'approved_at': '2026-12-17T00:00:00Z',
                                             'scope': 'test', 'conditions': ['x']}
    return {'blocked': [], 'policy': pol, 'sources': [
        {'path': DB_REL, 'expires_at': '2099-01-01T00:00:00Z', 'allowed_purposes': list(purposes), 'derived_use_allowed': False}]}


class GateTests(unittest.TestCase):
    def test_academic_default_off_and_separate_from_derived(self):
        path = ROOT / DB_REL
        with self.assertRaises(data_sources.DataSourceError):
            data_sources.require_usable(path, 'academic_experiment', registry=registry(False))
        self.assertTrue(data_sources.require_usable(path, 'academic_experiment', registry=registry(True)))
        with self.assertRaises(data_sources.DataSourceError):   # derived stays closed
            data_sources.require_usable(path, 'derived', registry=registry(True))
        self.assertFalse(data_sources.derived_allowed(registry(True)))

    def test_incomplete_approval_is_refused(self):
        reg = registry(True)
        del reg['policy']['academic_course_experiment']['approved_by']
        self.assertFalse(data_sources.academic_allowed(reg))

    def test_real_run_and_extract_refused_without_permission(self):
        with self.assertRaises(data_sources.DataSourceError):
            RD.run('real', out_dir=tempfile.mkdtemp(), steps=('eda',), registry=registry(False))
        with self.assertRaises(data_sources.DataSourceError):
            RD.extract(ROOT / DB_REL, registry=registry(False))


def make_db(path, n=6):
    conn = sqlite3.connect(path)
    conn.executescript("""
    CREATE TABLE videos (video_id TEXT PRIMARY KEY, channel_id TEXT, published_at TEXT, discovered_at TEXT,
      age_at_discovery_hours REAL, run_id TEXT, topic TEXT, query TEXT, title TEXT, tags_json TEXT, has_description INT,
      category_id TEXT, default_language TEXT, default_audio_language TEXT, duration_seconds REAL, definition TEXT,
      caption TEXT, made_for_kids INT, last_updated TEXT);
    CREATE TABLE video_snapshots (video_id TEXT, horizon TEXT, run_id TEXT, measured_at TEXT, age_hours REAL, status TEXT,
      view_count INT, like_count INT, comment_count INT, PRIMARY KEY (video_id, horizon));
    CREATE TABLE channel_snapshots (channel_id TEXT, run_id TEXT, measured_at TEXT, subscriber_count INT,
      subscribers_hidden INT, video_count INT, view_count INT);""")
    pub = datetime(2026, 12, 15, 10, tzinfo=timezone.utc)
    for i in range(n):
        p = pub + timedelta(hours=i)
        conn.execute('INSERT INTO videos VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                     (f'v{i}', f'c{i}', p.isoformat().replace('+00:00', 'Z'), (p + timedelta(hours=2)).isoformat(), 2, 'r', 'Science',
                      'q', 'Why is the sky blue?', '[]', 1, '28', 'en', 'en', 30, 'hd', 'false', 0, None))
        conn.execute('INSERT INTO video_snapshots VALUES (?,?,?,?,?,?,?,?,?)',
                     (f'v{i}', 't0', 'r', (p + timedelta(hours=2)).isoformat(), 2, 'ok', 10, 1, 0))
        if i < n - 1:   # last video: no h24 yet
            age = 24.0
            measured = p + timedelta(hours=age + (5 if i == 0 else 0))   # v0: reference mismatch
            conn.execute('INSERT INTO video_snapshots VALUES (?,?,?,?,?,?,?,?,?)',
                         (f'v{i}', 'h24', 'r', measured.isoformat(), age, 'ok', 500 * (i + 1) if i != 1 else 5, 3, 1))
        conn.execute('INSERT INTO channel_snapshots VALUES (?,?,?,?,?,?,?)', (f'c{i}', 'r', p.isoformat(), 100, 0, 5, 1000))
    conn.commit()
    conn.close()


class ExtractCleanTests(unittest.TestCase):
    def test_extract_is_read_only_and_clean_checks_reference(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / 'c.sqlite'
            make_db(db)
            before = db.read_bytes()
            raw = RD.extract(db, registry=registry(True))      # tmp path: outside data/, gate not path-bound
            self.assertEqual(db.read_bytes(), before)
            self.assertEqual(len(raw), 6)
            self.assertNotIn('like_count', raw.columns)
            cleaned, log, checks = RD.clean(raw)
            steps = {s['adim']: s['cikarilan'] for s in log}
            self.assertEqual(steps['h24 olcumu yok (henuz 24 sa dolmadi veya olcum kacti; hedef doldurulmaz)'], 1)
            self.assertEqual(steps[f'h24 referans sapmasi > {RD.REF_TOLERANCE_HOURS} sa'], 1)   # v0 removed
            self.assertEqual(len(cleaned), 4)
            self.assertEqual(checks['non_monotonic_t0_gt_h24'], 1)   # v1: t0 10 > h24 5, kept and counted
            self.assertEqual(checks['h24_reference'], 'yayin zamani (publishedAt)')

    def test_threshold_target_is_fixed_absolute(self):
        raw = RD.make_synthetic(n=300, seed=1)
        cleaned, _, _ = RD.clean(raw)
        y, ylog, yraw = RD.targets(cleaned)
        np.testing.assert_array_equal(y, (cleaned['h24_views'].values >= 1000).astype(int))
        np.testing.assert_allclose(np.expm1(ylog), yraw)


class LeakageSplitTests(unittest.TestCase):
    def test_leakage_guard(self):
        for fset in RD.FEATURE_SETS:
            self.assertTrue(RD.leakage_check(RD.feature_cols(fset)))
        for bad in ('h24_views', 't0_views', 'channel_id', 'discovered_at', 'query', 'like_count', 'weekday_views'):
            with self.assertRaises(Exception):
                RD.leakage_check(RD.feature_cols('full') + [bad])
        self.assertNotIn('weekday', RD.feature_cols('full'))
        self.assertNotIn('log_subscribers', RD.feature_cols('content_only'))

    def test_temporal_channel_split_is_disjoint_and_ordered(self):
        raw = RD.make_synthetic(n=900, seed=2)
        cleaned, _, _ = RD.clean(raw)
        X = RD.features(cleaned)
        parts, info = RD.temporal_channel_split(X)
        self.assertTrue(RD.assert_disjoint(X, parts))
        t = X['published_at']
        self.assertGreaterEqual(t[parts['val']].min(), t[parts['train']].max() + timedelta(hours=RD.GAP_HOURS))
        self.assertGreaterEqual(t[parts['test']].min(), t[parts['val']].max() + timedelta(hours=RD.GAP_HOURS))
        self.assertGreater(info['channel_overlap_removed']['test'], 0)



    def test_adaptive_temporal_boundary(self):
        import pandas as pd

        n = 300
        base = pd.Timestamp("2026-12-15T00:00:00Z")

        times = [
            base + pd.Timedelta(minutes=10 * i)
            for i in range(180)
        ] + [
            base + pd.Timedelta(hours=40, minutes=i)
            for i in range(120)
        ]

        X = pd.DataFrame({
            "published_at": times,
            "video_id": [f"v{i}" for i in range(n)],
            "channel_id": [f"c{i}" for i in range(n)]
        })

        parts, info = RD.temporal_channel_split(X)

        self.assertTrue(info["adaptive_boundary"])
        self.assertEqual(info["test_boundary"], 240)
        self.assertEqual(len(parts["test"]), 60)
        self.assertGreaterEqual(min(map(len, parts.values())), 30)
        self.assertTrue(RD.assert_disjoint(X, parts))

        t = X["published_at"]
        gap = pd.Timedelta(hours=RD.GAP_HOURS)

        self.assertGreaterEqual(
            t[parts["val"]].min(),
            t[parts["train"]].max() + gap
        )

        self.assertGreaterEqual(
            t[parts["test"]].min(),
            t[parts["val"]].max() + gap
        )

    def test_impossible_temporal_split_is_rejected(self):
        import pandas as pd

        X = pd.DataFrame({
            "published_at": pd.date_range(
                "2026-12-15", periods=300, freq="s", tz="UTC"
            ),
            "video_id": [f"v{i}" for i in range(300)],
            "channel_id": [f"c{i}" for i in range(300)]
        })

        with self.assertRaises(ValueError):
            RD.temporal_channel_split(X)


class BundleDecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        raw = RD.make_synthetic(n=1200, seed=3)
        cleaned, _, _ = RD.clean(raw)
        X = RD.features(cleaned)
        yc, yl, _ = RD.targets(cleaned)
        parts, _ = RD.temporal_channel_split(X)
        cls.model_dir = Path(cls.tmp.name) / 'decision_model'
        meta = {'data_origin': 'synthetic', 'threshold': 1000, 'expires_at': None, 'created_at': '2026-12-17T00:00:00+00:00',
                'eligible_for_activation_request': False}
        cls.card = RD.train_bundle(X, yc, yl, parts, 'logreg', 'ridge', {'cls': 'C=1.0', 'reg': 'alpha=1.0'},
                                   cls.model_dir, meta, n_members=2)
        cls.items = [{'topic_key': 'Clouds', 'title': 'How do clouds form?', 'umbrella': 'Science', 'category_id': '28', 'n_tags': 3},
                     {'topic_key': 'Space', 'title': 'Why does the Moon have phases?', 'umbrella': 'Space', 'category_id': '28', 'n_tags': 3}]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_synthetic_decision_is_labelled_and_not_learned(self):
        card, bundle = LD.load_bundle(self.model_dir)
        rep = LD.decide(card, bundle, self.items)
        self.assertIn('SENTETIK', rep['WARNING'])
        self.assertEqual(rep['mode'], 'simulation_synthetic')
        n_hours = 1 if card['time_independent'] else len(LD.plan_settings()[1])   # hour is not a candidate axis when not a model input
        self.assertEqual(len(rep['candidates']), 2 * len(LD.plan_settings()[0]) * n_hours)
        for c in rep['candidates']:
            self.assertIn('support_counts', c)
            self.assertTrue(0 <= c['p_success'] <= 1)
        if rep['choice']:
            self.assertFalse(rep['choice']['learned_from_real_data'])
            self.assertEqual(rep['choice']['decision_kind'], 'synthetic_demo')
            chosen = next(c for c in rep['candidates'] if c['id'] == rep['choice']['id'])
            self.assertTrue(chosen['supported'])
        out = Path(self.tmp.name) / 'sim'
        LD.write_report(rep, out)
        self.assertFalse((out / 'handoff_strategy_input.json').exists())   # synthetic never hands off
        self.assertTrue((out / 'decision_report.md').read_text(encoding='utf-8').count('SENTETIK') >= 1)

    def test_unsupported_hour_gets_no_learned_choice(self):
        card, bundle = LD.load_bundle(self.model_dir)
        card = copy.deepcopy(card)
        card['support']['hour_tsi'] = [3] * 500          # no data near any production slot
        rep = LD.decide(card, bundle, self.items)
        self.assertTrue(card['time_independent'])
        self.assertIsNotNone(rep['choice'])                 # hour is not a model input -> no hour gate
        self.assertTrue(all(c['support_counts']['publish_hour'] == 'model girdisi degil' for c in rep['candidates']))
        self.assertEqual(len({c['publish_slot_tsi'] for c in rep['candidates']}), 1)
        card['support']['topic'] = {}                       # topic/duration support is still enforced
        rep = LD.decide(card, bundle, self.items)
        self.assertIsNone(rep['choice'])
        self.assertIn('topic', rep['unsupported_reasons'])
        self.assertIn('fallback', rep)

    def test_tampered_or_real_without_permission_or_expired_is_refused(self):
        d = Path(self.tmp.name) / 'bad'
        d.mkdir(exist_ok=True)
        card = json.loads((self.model_dir / 'model_card.json').read_text(encoding='utf-8'))
        (d / 'bundle.joblib').write_bytes((self.model_dir / 'bundle.joblib').read_bytes() + b'x')
        (d / 'model_card.json').write_text(json.dumps(card), encoding='utf-8')
        with self.assertRaises(LD.BundleError):
            LD.load_bundle(d)
        real = dict(card, data_origin='prospective_academic', expires_at='2099-01-01T00:00:00Z')
        (d / 'bundle.joblib').write_bytes((self.model_dir / 'bundle.joblib').read_bytes())
        (d / 'model_card.json').write_text(json.dumps(real), encoding='utf-8')
        with self.assertRaises(data_sources.DataSourceError):
            LD.load_bundle(d, registry=registry(False))
        self.assertTrue(LD.load_bundle(d, registry=registry(True))[0])
        (d / 'model_card.json').write_text(json.dumps(dict(real, expires_at='2020-01-01T00:00:00Z')), encoding='utf-8')
        with self.assertRaises(LD.BundleError):
            LD.load_bundle(d, registry=registry(True))


class ExperimentalActiveTests(unittest.TestCase):
    def test_synthetic_model_refused_for_experimental_active(self):
        with tempfile.TemporaryDirectory() as d:
            raw = RD.make_synthetic(n=1200, seed=4)
            cleaned, _, _ = RD.clean(raw)
            X = RD.features(cleaned)
            yc, yl, _ = RD.targets(cleaned)
            parts, _ = RD.temporal_channel_split(X)
            md = Path(d) / 'm'
            RD.train_bundle(X, yc, yl, parts, 'logreg', 'ridge', {'cls': 'C=1.0', 'reg': 'alpha=1.0'}, md,
                            {'data_origin': 'synthetic', 'threshold': 1000, 'expires_at': None}, n_members=2)
            with self.assertRaises(LD.BundleError):
                LD.experimental_decision(['Clouds'], model_dir=md, out_dir=Path(d) / 'o')

    def test_experimental_decision_is_labelled_and_engine_compatible(self):
        try:
            md = LD.find_bundle('real')
            LD.load_bundle(md)
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f'gercek akademik model yok/izin kapali: {exc}')
        topics = [i['topic_key'] for i in LD.content_items()]
        with tempfile.TemporaryDirectory() as d:
            dec = LD.experimental_decision(topics, out_dir=Path(d) / 'o')
            self.assertEqual(dec['decision_type'], 'learned_experimental')
            self.assertTrue(dec['learned'])
            card = json.loads((md / 'model_card.json').read_text(encoding='utf-8'))
            self.assertEqual(dec['insufficient_evidence'], not card.get('eligible_for_activation_request'))
            self.assertNotIn(dec['topic'], dec['excluded_topics'])
            self.assertIn(dec['duration_band'], ('1-15', '16-30', '31-45', '46-60'))
            engine = load('t_engine_exp', 'src/27_decision_engine.py')
            engine.write_outputs(dec, Path(d) / 'dec')
            self.assertEqual(json.loads((Path(d) / 'dec' / 'strategy_input.json').read_text(encoding='utf-8'))['decision_type'],
                             'learned_experimental')

    def test_prepare_rejects_topic_with_learned_experimental_and_autopilot_untouched(self):
        src = (ROOT / 'auto_shorts.py').read_text(encoding='utf-8')
        self.assertIn("('prepare',lambda:prepare(False,None,excluded))", src)   # autopilot path: no learned flag
        self.assertIn("--learned-experimental ile --topic birlikte kullanilamaz", src)


class ShadowTests(unittest.TestCase):
    def test_shadow_never_raises_or_changes_production_decision(self):
        decision = {'topic': 'Clouds', 'duration_band': '16-30', 'decision_type': 'heuristic_exploration', 'learned': False,
                    'insufficient_evidence': True, 'excluded_topics': []}
        before = copy.deepcopy(decision)
        with tempfile.TemporaryDirectory() as d:
            row = LD.shadow(decision, out_dir=Path(d))
            self.assertEqual(decision, before)
            if row is not None:
                self.assertIn(row['status'], ('ok', 'no_model', 'error'))
                self.assertEqual(row['production_topic'], 'Clouds')
                self.assertTrue((Path(d) / 'shadow_log.jsonl').is_file())
            self.assertIsNotNone(LD.shadow({'garbage': True}, out_dir=Path(d)))   # bad input -> logged, no exception

    def test_learned_mode_has_no_active(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'decision.json'
            p.write_text(json.dumps({'learned_mode': 'active'}), encoding='utf-8')
            self.assertEqual(LD.learned_mode(p), 'shadow')
            p.write_text(json.dumps({'learned_mode': 'off'}), encoding='utf-8')
            self.assertEqual(LD.learned_mode(p), 'off')


if __name__ == '__main__':
    unittest.main()


class ActiveIntegrationTests(unittest.TestCase):
    def test_mode_values_and_set(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'decision.json'
            p.write_text('{"learned_mode": "shadow"}', encoding='utf-8')
            LD.set_mode('learned_experimental', p)
            self.assertEqual(LD.learned_mode(p), 'learned_experimental')
            with self.assertRaises(ValueError):
                LD.set_mode('active', p)

    def _real_like(self, d, fset):
        """Synthetic bundle relabelled as academic real data (registry on this machine must allow it)."""
        raw = RD.make_synthetic(n=1200, seed=5)
        cleaned, _, _ = RD.clean(raw)
        X = RD.features(cleaned)
        yc, yl, _ = RD.targets(cleaned)
        parts, _ = RD.temporal_channel_split(X)
        md = Path(d) / fset
        RD.train_bundle(X, yc, yl, parts, 'logreg', 'ridge', {'cls': 'C=1.0', 'reg': 'alpha=1.0'}, md,
                        {'data_origin': 'prospective_academic', 'threshold': 1000, 'expires_at': '2099-01-01T00:00:00Z',
                         'eligible_for_activation_request': False}, n_members=2, fset=fset)
        return md

    def test_time_independent_decision_at_unsupported_hours(self):
        if not data_sources.academic_allowed():
            self.skipTest('akademik izin bu makinede kapali')
        topics = [i['topic_key'] for i in LD.content_items()]
        with tempfile.TemporaryDirectory() as d:
            md = self._real_like(d, 'content_no_time')
            card = json.loads((md / 'model_card.json').read_text(encoding='utf-8'))
            card['support']['hour_tsi'] = [3] * 500               # no data near 12:00/14:00 TSI
            (md / 'model_card.json').write_text(json.dumps(card), encoding='utf-8')
            self.assertNotIn('hour_sin', card['feature_cols'])
            for utc_h, label in ((8, '12:00'), (10, '14:00'), (6, '10:00')):   # 12:00 = Ocean Salt case
                dec = LD.experimental_decision(topics, model_dir=md, out_dir=Path(d) / 'o',
                                               now=datetime(2026, 12, 18, utc_h, 50, tzinfo=timezone.utc))
                self.assertEqual(dec['decision_type'], 'learned_experimental')
                self.assertTrue(dec['experimental'])
                self.assertFalse(dec['model_reliable'])
                self.assertEqual(dec['expected_publish_hour_tsi'], label)
                self.assertIn(dec['planned_duration_seconds'], LD.plan_settings()[0])
                rep = json.loads(Path(dec['evidence']['report']).read_text(encoding='utf-8'))
                self.assertTrue(rep['candidate_space']['time_independent_model'])
                self.assertTrue(all(c['support_counts']['publish_hour'] == 'model girdisi degil' for c in rep['candidates']))
            hourly = self._real_like(d, 'content_only')            # an hour-based model is still hour-gated
            c2 = json.loads((hourly / 'model_card.json').read_text(encoding='utf-8'))
            c2['support']['hour_tsi'] = [3] * 500
            (hourly / 'model_card.json').write_text(json.dumps(c2), encoding='utf-8')
            with self.assertRaises(LD.BundleError):
                LD.experimental_decision(topics, model_dir=hourly, out_dir=Path(d) / 'o2',
                                         now=datetime(2026, 12, 18, 8, 50, tzinfo=timezone.utc))

    def test_find_bundle_skips_hour_models(self):
        with tempfile.TemporaryDirectory() as d:
            for name, cols in (('real_dm_a', ['hour_sin', 'topic']), ('real_dm_b', ['topic'])):
                m = Path(d) / name / 'decision_model'
                m.mkdir(parents=True)
                (m / 'model_card.json').write_text(json.dumps({'data_origin': 'prospective_academic', 'feature_cols': cols,
                                                                'created_at': '2026-12-18T00:00:02' if name.endswith('a') else '2026-12-18T00:00:01'}),
                                                    encoding='utf-8')
            self.assertEqual(LD.find_bundle('real', root=Path(d)).parent.name, 'real_dm_b')   # newer hour model skipped
            self.assertEqual(LD.find_bundle('real', root=Path(d), time_free=False).parent.name, 'real_dm_a')
            (Path(d) / 'real_dm_b' / 'decision_model' / 'model_card.json').unlink()
            with self.assertRaises(LD.BundleError):
                LD.find_bundle('real', root=Path(d))

    def test_xgboost_fit_predict_if_installed(self):
        xgb = RD._xgb()
        if xgb is None:
            self.skipTest('xgboost kurulu degil')
        raw = RD.make_synthetic(n=600, seed=6)
        cleaned, _, _ = RD.clean(raw)
        X = RD.features(cleaned)
        yc, yl, _ = RD.targets(cleaned)
        num = RD.FEATURE_SETS[RD.DECISION_FSET]
        cols = RD.feature_cols(RD.DECISION_FSET)
        for (label, m) in RD.classifier_grid(0, num)['xgboost'][:1]:
            m.fit(X[cols], yc)
            p = m.predict_proba(X[cols])[:, 1]
            self.assertEqual(p.shape, (len(X),))
            self.assertTrue(((p >= 0) & (p <= 1)).all())
        for (label, m) in RD.regressor_grid(0, num)['xgboost'][:1]:
            m.fit(X[cols], yl)
            self.assertEqual(m.predict(X[cols]).shape, (len(X),))

    def test_decision_feature_set_has_no_time(self):
        cols = RD.feature_cols(RD.DECISION_FSET)
        self.assertFalse(set(cols) & {'hour_sin', 'hour_cos', 'weekday'})
        self.assertTrue(RD.leakage_check(cols))

    def test_engine_outputs_carry_experimental_flags_and_fallback(self):
        engine = load('t_engine_flags', 'src/27_decision_engine.py')
        with tempfile.TemporaryDirectory() as d:
            dec = {'created_at_utc': 'x', 'decision_type': 'learned_experimental', 'topic': 'Clouds', 'duration_band': '16-30',
                   'insufficient_evidence': True, 'experimental': True, 'model_reliable': False, 'planned_duration_seconds': 20.0,
                   'expected_publish_hour_tsi': '18:00'}
            engine.write_outputs(dec, Path(d))
            s = json.loads((Path(d) / 'strategy_input.json').read_text(encoding='utf-8'))
            self.assertEqual((s['planned_duration_seconds'], s['model_reliable'], s['experimental']), (20.0, False, True))
            fb = {'created_at_utc': 'y', 'decision_type': 'heuristic_exploration', 'topic': 'Honey', 'duration_band': '16-30',
                  'insufficient_evidence': True, 'learned_fallback': {'reason': 'BundleError: x'}}
            engine.write_outputs(fb, Path(d))
            rows = [json.loads(l) for l in (Path(d) / 'decision_log.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(rows[-1]['learned_fallback']['reason'], 'BundleError: x')
            self.assertNotIn('planned_duration_seconds', json.loads((Path(d) / 'strategy_input.json').read_text(encoding='utf-8')))

    def test_planned_duration_reaches_audio_gate(self):
        import test_short_format as sf
        with tempfile.TemporaryDirectory() as d:
            base = sf.space_draft()
            _, t0 = sf.run_produce(copy.deepcopy(base), 0.30, Path(d) / 'a')          # ~20.7 s, no plan
            planned = copy.deepcopy(base)
            planned.setdefault('duration_decision', {})['planned_seconds'] = 20.0
            draft, t1 = sf.run_produce(planned, 0.30, Path(d) / 'b')
            self.assertGreater(t0['duration_seconds'], 20.0)
            self.assertLessEqual(t1['duration_seconds'], 20.0)
            self.assertTrue(t1['planned_met'])
            self.assertGreaterEqual(len(draft['beats_removed']), 1)
            planned25 = copy.deepcopy(base)
            planned25.setdefault('duration_decision', {})['planned_seconds'] = 25.0
            _, t2 = sf.run_produce(planned25, 0.30, Path(d) / 'c')
            self.assertAlmostEqual(t2['duration_seconds'], t0['duration_seconds'], places=2)
            tiny = copy.deepcopy(base)
            tiny.setdefault('duration_decision', {})['planned_seconds'] = 5.0    # unreachable -> accepted within hard max
            _, t3 = sf.run_produce(tiny, 0.30, Path(d) / 'e')
            self.assertFalse(t3['planned_met'])
            self.assertLessEqual(t3['duration_seconds'], t3['gate_limit_seconds'])
            self.assertTrue(any('Planlanan sure' in w for w in t3['warnings']))

    def test_per_date_approved_hard_caps(self):
        import autopilot as ap
        auto = {'daily_limits': {'default': 0, 'by_date_tsi': {'2026-12-17': 4, '2026-12-18': 3}, 'hard_max_per_day': 3,
                                 'hard_max_by_date_tsi': {'2026-12-17': 4}}}
        self.assertEqual(ap.day_limit(auto, '2026-12-17', state={}), 4)
        self.assertEqual(ap.day_limit(auto, '2026-12-18', state={'day_limits': {'2026-12-18': 5}}), 3)
        real = json.loads((ROOT / 'config' / 'upload_policy.json').read_text(encoding='utf-8'))['autonomous_private_upload']['daily_limits']
        self.assertEqual(real['hard_max_per_day'], 3)
        self.assertEqual(real['hard_max_by_date_tsi'], {'2026-12-17': 4, '2026-12-19': 5})
        self.assertTrue(all(
            v <= real['hard_max_by_date_tsi'].get(k, 3)
            for k, v in real['by_date_tsi'].items()
        ))
        self.assertEqual(real['by_date_tsi']['2026-12-19'], 5)
        self.assertEqual(real['by_date_tsi']['2026-12-20'], 3)
