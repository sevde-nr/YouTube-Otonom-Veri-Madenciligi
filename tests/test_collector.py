"""Offline tests for the prospective collector (fake API, temporary SQLite)."""
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from _helpers import ROOT, load

col = load('collector', 'src/20_prospective_collector.py')
T0 = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)


def cfg(**changes):
    c = col.load_config(ROOT / 'config' / 'collector.json')
    # Deadline is tested separately; the shared fixture must not depend on the real collection end date.
    c = dict(c, queries={'Space': ['space', 'nasa'], 'Science': ['physics']}, search_calls_per_run=2,
             collection_end_utc=None)
    c.update(changes)
    return c


class FakeClient:
    """Simulates YouTube: videos gain views linearly with age."""

    def __init__(self, videos):
        self.videos = videos  # id -> dict(published, duration, live, channel, private)
        self.calls = []
        self.now = T0

    def get(self, endpoint, params):
        self.calls.append((endpoint, dict(params)))
        if endpoint == 'search':
            after, before = col.parse_ts(params['publishedAfter']), col.parse_ts(params['publishedBefore'])
            ids = [v for v, d in self.videos.items() if after <= d['published'] <= before]
            return {'items': [{'id': {'videoId': v}} for v in ids][: params['maxResults']]}
        if endpoint == 'videos':
            items = []
            for vid in params['id'].split(','):
                d = self.videos.get(vid)
                if not d or d.get('deleted'):
                    continue
                age = (self.now - d['published']).total_seconds() / 3600
                items.append({'id': vid,
                              'snippet': {'publishedAt': col.iso(d['published']), 'channelId': d['channel'],
                                          'title': d.get('title', f'title {vid}'), 'tags': ['a'], 'description': 'x',
                                          'liveBroadcastContent': 'live' if d.get('live') else 'none', 'categoryId': '27'},
                              'contentDetails': {'duration': d['duration'], 'definition': 'hd', 'caption': 'false'},
                              'status': {'privacyStatus': 'private' if d.get('private') else 'public', 'madeForKids': False},
                              'statistics': {'viewCount': str(int(100 * age)), 'likeCount': '1', 'commentCount': '0'}})
            return {'items': items}
        if endpoint == 'channels':
            return {'items': [{'id': c, 'statistics': {'subscriberCount': '1000', 'videoCount': '10', 'viewCount': '5000'}}
                              for c in params['id'].split(',')]}
        raise AssertionError(endpoint)


def fake_world():
    return {
        'ok1': {'published': T0 - timedelta(hours=2), 'duration': 'PT40S', 'channel': 'C1'},
        'ok2': {'published': T0 - timedelta(hours=5), 'duration': 'PT2M50S', 'channel': 'C2'},
        'long': {'published': T0 - timedelta(hours=3), 'duration': 'PT5M', 'channel': 'C3'},
        'live': {'published': T0 - timedelta(hours=1), 'duration': 'PT30S', 'channel': 'C4', 'live': True},
        'old': {'published': T0 - timedelta(days=3), 'duration': 'PT30S', 'channel': 'C5'},
    }


class TestCollector(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.conn = col.connect(Path(self.tmp.name) / 'db.sqlite')
        self.client = FakeClient(fake_world())

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def run_at(self, when, c=None):
        self.client.now = when
        return col.run(c or cfg(), self.conn, self.client, now=when)

    def test_config_guards(self):
        base = json.loads((ROOT / 'config' / 'collector.json').read_text(encoding='utf-8'))
        for bad in ({'search_order': 'viewCount'}, {'retention_days': 60}, {'horizons_hours': [72, 24]}):
            path = Path(self.tmp.name) / 'c.json'
            path.write_text(json.dumps(dict(base, **bad)), encoding='utf-8')
            with self.assertRaises(ValueError, msg=bad):
                col.load_config(path)

    def test_discovery_filters_and_t0(self):
        summary = self.run_at(T0)
        self.assertEqual(summary['status'], 'ok')
        ids = {r[0] for r in self.conn.execute('SELECT video_id FROM videos')}
        self.assertEqual(ids, {'ok1', 'ok2'})  # long, live and outside-window videos are excluded
        search = [p for e, p in self.client.calls if e == 'search']
        self.assertTrue(all(p['order'] == 'date' for p in search))
        age = self.conn.execute("SELECT age_at_discovery_hours FROM videos WHERE video_id='ok1'").fetchone()[0]
        self.assertAlmostEqual(age, 2.0, places=2)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM video_snapshots WHERE horizon='t0'").fetchone()[0], 2)
        self.assertEqual(self.conn.execute('SELECT COUNT(DISTINCT channel_id) FROM channel_snapshots').fetchone()[0], 2)

    def test_fixed_horizon_snapshots(self):
        self.run_at(T0)
        self.run_at(T0 + timedelta(hours=10))   # nothing due yet
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM video_snapshots WHERE horizon='h24'").fetchone()[0], 0)
        self.run_at(T0 + timedelta(hours=21))   # ok1 age 23h, ok2 age 26h -> both inside 24+-6
        rows = dict(self.conn.execute("SELECT video_id, age_hours FROM video_snapshots WHERE horizon='h24'").fetchall())
        self.assertEqual(set(rows), {'ok1', 'ok2'})
        self.assertTrue(all(18 <= a <= 30 for a in rows.values()))
        self.run_at(T0 + timedelta(hours=23))   # already measured -> not duplicated
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM video_snapshots WHERE horizon='h24'").fetchone()[0], 2)

    def test_deleted_or_private_videos_are_removed_with_tombstone(self):
        self.run_at(T0)
        self.client.videos['ok1']['deleted'] = True
        self.client.videos['ok2']['private'] = True
        self.run_at(T0 + timedelta(hours=21))
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM videos').fetchone()[0], 0)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM video_snapshots').fetchone()[0], 0)
        reasons = dict(self.conn.execute('SELECT video_id, reason FROM removed_videos').fetchall())
        self.assertEqual(reasons, {'ok1': 'deleted_or_unavailable', 'ok2': 'privacy_private'})
        # a removed video is never re-registered by a later discovery
        self.client.videos['ok1']['deleted'] = False
        self.run_at(T0 + timedelta(hours=22))
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM videos WHERE video_id='ok1'").fetchone()[0], 0)

    def test_quota_budget_stops_run(self):
        summary = self.run_at(T0, cfg(daily_search_call_budget=1))
        self.assertEqual(summary['status'], 'quota_stopped')
        self.assertEqual(len([1 for e, _ in self.client.calls if e == 'search']), 1)

    def test_query_rotation(self):
        self.run_at(T0, cfg(search_calls_per_run=1))
        self.run_at(T0 + timedelta(hours=1), cfg(search_calls_per_run=1))
        queried = [p['q'] for e, p in self.client.calls if e == 'search']
        self.assertEqual(len(set(queried)), 2)

    def test_retention_purge_without_refresh(self):
        c = cfg(refresh_metadata=False)
        self.run_at(T0, c)
        export_dir = Path(self.tmp.name) / 'exports'
        manifest = col.export(self.conn, export_dir, now=T0, cfg=c)
        self.assertEqual(manifest['rows'], 2)
        self.assertFalse(manifest['derived_metrics_allowed'])
        self.assertEqual(col.parse_ts(manifest['expires_at']), T0 + timedelta(days=30))
        removed = col.purge(self.conn, c, T0 + timedelta(days=30, seconds=1), [export_dir])
        self.assertGreater(removed, 0)
        for table in ('videos', 'video_snapshots', 'channel_snapshots', 'derived_artifacts'):
            self.assertEqual(self.conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0], 0, table)
        self.assertEqual(list(export_dir.glob('*')), [])

    def test_refresh_keeps_metadata_but_never_extends_old_stats(self):
        c = cfg()
        self.run_at(T0, c)
        self.client.videos['ok1']['title'] = 'yeni baslik'
        self.run_at(T0 + timedelta(days=26), c)   # 30-5 days -> refresh due
        row = self.conn.execute("SELECT title, last_updated FROM videos WHERE video_id='ok1'").fetchone()
        self.assertEqual(row[0], 'yeni baslik')
        self.assertEqual(col.parse_ts(row[1]), T0 + timedelta(days=26))
        self.run_at(T0 + timedelta(days=31), c)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM videos').fetchone()[0], 2)
        stats = self.conn.execute('SELECT MIN(measured_at) FROM video_snapshots').fetchone()[0]
        self.assertTrue(stats is None or col.parse_ts(stats) >= T0 + timedelta(days=1))
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM video_snapshots WHERE horizon='t0'").fetchone()[0], 0)

    def test_refresh_removes_videos_that_became_private(self):
        self.run_at(T0)
        self.client.videos['ok2']['private'] = True
        summary = self.run_at(T0 + timedelta(days=26))
        self.assertEqual(summary['removed'], 1)
        self.assertEqual({r[0] for r in self.conn.execute('SELECT video_id FROM videos')}, {'ok1'})

    def test_registered_derived_artifact_is_purged_but_outside_files_are_not(self):
        c = cfg()
        inside = Path(self.tmp.name) / 'model.bin'
        inside.write_bytes(b'x')
        outside_dir = tempfile.TemporaryDirectory()
        self.addCleanup(outside_dir.cleanup)
        outside = Path(outside_dir.name) / 'model.bin'
        outside.write_bytes(b'x')
        for p in (inside, outside):
            col.register_artifact(self.conn, p, 'model', T0 + timedelta(days=1), c, T0)
        col.purge(self.conn, c, T0 + timedelta(days=2), [Path(self.tmp.name)])
        self.assertFalse(inside.exists())
        self.assertTrue(outside.exists())

    def test_quality_report_flags_problems(self):
        c = cfg(horizons_hours=[24, 72, 168])  # fixture: no h48 so the window at 60 h has nothing else due
        self.run_at(T0, c)
        self.run_at(T0 + timedelta(hours=21), c)
        q = col.quality_report(self.conn, c, T0 + timedelta(hours=21))
        self.assertEqual(q['issues'], [])
        self.assertEqual(q['horizon_coverage']['h24']['eligible'], 0)
        self.conn.execute("UPDATE video_snapshots SET view_count=0 WHERE horizon='h24' AND video_id='ok1'")
        late = T0 + timedelta(hours=60)   # h24 window passed for both; ok1 decreasing, nothing missing
        q = col.quality_report(self.conn, c, late)
        self.assertEqual(q['nonmonotonic_view_series'], 1)
        self.assertEqual(q['horizon_coverage']['h24'], {'eligible': 2, 'measured': 2, 'rate': 1.0})
        self.conn.execute("DELETE FROM video_snapshots WHERE horizon='h24' AND video_id='ok2'")
        q = col.quality_report(self.conn, c, late)
        self.assertEqual(q['missing_horizon_measurements'], 1)

    def test_compliance_and_schedule_guards(self):
        base = json.loads((ROOT / 'config' / 'collector.json').read_text(encoding='utf-8'))
        path = Path(self.tmp.name) / 'c.json'
        bad = [
            {'stats_retention_days': 31},
            {'compliance': {'mode': 'amendment_36m'}},          # no acceptance date
            {'compliance': {'mode': 'unknown'}},
            {'runs_per_day': 1},                                 # 24 h gap > 2*6 h tolerance
            {'refresh_before_expiry_days': 30},
        ]
        for change in bad:
            path.write_text(json.dumps(dict(base, **change)), encoding='utf-8')
            with self.assertRaises(ValueError, msg=change):
                col.load_config(path)
        path.write_text(json.dumps(dict(base, stats_retention_days=365, compliance={
            'mode': 'amendment_36m', 'amendment_accepted_on': '2026-12-01'})), encoding='utf-8')
        c = col.load_config(path)
        self.assertTrue(col.derived_metrics_allowed(c))
        self.assertFalse(c['compliance']['real_api_runs_approved'])
        self.assertFalse(col.derived_metrics_allowed(col.load_config(ROOT / 'config' / 'collector.json')))

    def test_real_client_requires_approval(self):
        blocked = cfg(compliance={'mode': 'strict_30d', 'amendment_accepted_on': None, 'real_api_runs_approved': False})
        with self.assertRaises(RuntimeError):
            col.real_client(blocked)

    def test_estimate_within_budgets(self):
        e = col.estimate(self.conn, col.load_config(ROOT / 'config' / 'collector.json'), T0)
        self.assertTrue(e['search_bucket_ok'])
        self.assertTrue(e['unit_budget_ok'])
        self.assertEqual(e['search_calls_per_day'], 48)
        self.assertEqual(e['new_videos_per_run_basis'], 'upper_bound_no_real_runs_yet')

    def test_run_lock_blocks_overlap(self):
        lock = Path(self.tmp.name) / 'x.lock'
        with col.RunLock(lock):
            with self.assertRaises(RuntimeError):
                with col.RunLock(lock):
                    pass
        self.assertFalse(lock.exists())

    def test_schema_v1_database_is_migrated(self):
        import sqlite3
        path = Path(self.tmp.name) / 'v1.sqlite'
        old = sqlite3.connect(str(path))
        old.execute('CREATE TABLE videos (video_id TEXT PRIMARY KEY, channel_id TEXT, published_at TEXT, discovered_at TEXT, '
                    'age_at_discovery_hours REAL, run_id TEXT, topic TEXT, query TEXT, title TEXT, tags_json TEXT, '
                    'has_description INTEGER, category_id TEXT, default_language TEXT, default_audio_language TEXT, '
                    'duration_seconds INTEGER, definition TEXT, caption TEXT, made_for_kids INTEGER)')
        old.execute("INSERT INTO videos VALUES ('v','c','2026-12-01T00:00:00Z','2026-12-01T01:00:00Z',1,'r','t','q','x','[]',1,"
                    "NULL,NULL,NULL,30,NULL,NULL,NULL)")
        old.commit()
        old.close()
        conn = col.connect(path)
        self.assertEqual(conn.execute("SELECT last_updated FROM videos").fetchone()[0], '2026-12-01T01:00:00Z')
        conn.close()

    def test_tombstone_blocks_rediscovery_until_it_expires(self):
        c = cfg(refresh_metadata=False)
        self.run_at(T0, c)
        self.client.videos['ok1']['private'] = True
        self.run_at(T0 + timedelta(hours=21), c)
        self.client.videos['ok1']['private'] = False
        self.client.videos['ok1']['published'] = T0 + timedelta(days=31)   # re-appears in a later search window
        self.run_at(T0 + timedelta(days=31, hours=2), c)                     # tombstone (30 d) expired -> new discovery
        row = self.conn.execute("SELECT age_at_discovery_hours FROM videos WHERE video_id='ok1'").fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM removed_videos WHERE video_id='ok1'").fetchone()[0], 0)

    def test_amendment_mode_uses_calendar_months(self):
        c = dict(cfg(), stats_retention_days=1096,
                 compliance={'mode': 'amendment_36m', 'amendment_accepted_on': '2026-12-01', 'real_api_runs_approved': False})
        now = datetime(2027, 3, 31, tzinfo=timezone.utc)
        self.assertEqual(col.stats_cutoff(c, now), datetime(2024, 3, 31, tzinfo=timezone.utc))
        self.assertEqual(col.months_before(datetime(2027, 5, 31, tzinfo=timezone.utc), 3), datetime(2027, 2, 28, tzinfo=timezone.utc))

    def test_export_records_measurement_delay(self):
        self.run_at(T0)
        self.run_at(T0 + timedelta(hours=21))
        export_dir = Path(self.tmp.name) / 'exports'
        m = col.export(self.conn, export_dir, now=T0 + timedelta(hours=21), cfg=cfg())
        import csv as _csv
        with open(m['data_file'], encoding='utf-8', newline='') as stream:
            rows = list(_csv.DictReader(stream))
        delays = {r['video_id']: float(r['h24_delay_hours']) for r in rows}
        self.assertAlmostEqual(delays['ok1'], -1.0, places=2)   # measured at age 23 h
        self.assertAlmostEqual(delays['ok2'], 2.0, places=2)    # measured at age 26 h

    def test_api_key_is_redacted(self):
        client = col.YouTubeClient('SECRETKEY123')
        self.assertEqual(client._redact('url?key=SECRETKEY123'), 'url?key=***')
        with self.assertRaises(ValueError):
            col.YouTubeClient('')


class TestDeadlineAndRotation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.conn = col.connect(Path(self.tmp.name) / 'c.sqlite')

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def test_rotation_balances_topics(self):
        c = cfg(queries={'A': ['a1', 'a2', 'a3', 'a4'], 'B': ['b1', 'b2'], 'C': ['c1']}, search_calls_per_run=4)
        client = FakeClient({})
        seen = []
        for i in range(3):
            now = T0 + timedelta(hours=4 * i)
            client.now = now
            col.run(c, self.conn, client, now)
            seen.append([p['q'] for e, p in client.calls if e == 'search'][-4:])
        self.assertEqual({q[0] for q in seen[0][:3]}, {'a', 'b', 'c'})   # every topic in the first run
        flat = [q for run in seen for q in run]
        self.assertEqual(sorted({q[0] for q in flat}), ['a', 'b', 'c'])
        self.assertLessEqual(max(flat.count(q) for q in flat) - min(flat.count(q) for q in set(flat)), 2)

    def test_hard_stop_makes_no_api_call(self):
        c = cfg(collection_end_utc=col.iso(T0))
        client = FakeClient(fake_world())
        summary = col.run(c, self.conn, client, T0 + timedelta(minutes=1))
        self.assertEqual(summary['status'], 'collection_ended')
        self.assertEqual(client.calls, [])
        before = col.run(cfg(collection_end_utc=col.iso(T0 + timedelta(days=1))), self.conn, client, T0)
        self.assertEqual(before['status'], 'ok')
        self.assertGreater(before['run_report']['quota_cost_total'], 0)
        self.assertEqual(sum(before['run_report']['topic_distribution_new'].values()), before['new_videos'])
        self.assertGreater(before['new_videos'], 0)

    def test_horizon_feasibility_by_deadline(self):
        c = cfg(collection_end_utc=col.iso(T0 + timedelta(hours=60)), max_query_window_hours=36)
        f = col.horizon_feasibility(c, T0, 240)
        self.assertGreater(f['h24']['videos_upper_bound'], f['h48']['videos_upper_bound'])
        self.assertGreater(f['h48']['videos_upper_bound'], f['h72']['videos_upper_bound'])
        self.assertTrue(f['h72']['feasible'])           # old-at-discovery videos can still reach 72 h
        self.assertFalse(f['h168']['feasible'])         # impossible within 60 h
        self.assertLessEqual(f['h24']['videos_upper_bound'], 600)  # never more than discovered (10/h * 60 h)

    def test_horizon_counts_from_publication_with_observed_ages(self):
        c = cfg(collection_end_utc=col.iso(T0 + timedelta(hours=63)), max_query_window_hours=36)
        fresh = col.horizon_feasibility(c, T0, 240, observed_ages=[0.0] * 60)     # discovered at publication
        self.assertEqual(fresh['h72']['videos_upper_bound'], 0)                   # 63 h < 72 h: impossible
        old = col.horizon_feasibility(c, T0, 240, observed_ages=[31.0] * 60)      # discovered 31 h after publication
        self.assertGreater(old['h72']['videos_upper_bound'], 0)
        self.assertEqual(old['h24']['videos_upper_bound'], 0)                     # 31 h > 24 + 6: h24 missed
        self.assertEqual(fresh['age_distribution'], 'gozlenen (veritabani)')

if __name__ == '__main__':
    unittest.main()
