"""Data-source gate: legacy data refused, active sources limited by expiry and purpose."""
import subprocess
import sys
import unittest
from datetime import datetime, timezone

from _helpers import ROOT, load

ds = load('data_sources', 'src/data_sources.py')
NOW = datetime(2026, 12, 16, tzinfo=timezone.utc)


class TestDataSources(unittest.TestCase):
    def test_legacy_and_derived_outputs_are_blocked(self):
        for rel in ('data/raw/youtube_dataset_all_raw.csv', 'data/processed/youtube_dataset_model_ready_growth.csv',
                    'data/snapshots/video_growth_analysis_2026-10-17.csv', 'outputs/strategy/strategy_report.json'):
            for purpose in ('derived', 'raw_display'):
                with self.assertRaises(ds.DataSourceError, msg=rel):
                    ds.require_usable(ROOT / rel, purpose, NOW)

    def test_refreshed_source_rules(self):
        path = ROOT / 'data/refreshed/youtube_dataset_refreshed_2026-12-15.csv'
        self.assertTrue(ds.require_usable(path, 'quality_check', NOW))
        with self.assertRaises(ds.DataSourceError):
            ds.require_usable(path, 'derived', NOW)
        with self.assertRaises(ds.DataSourceError):
            ds.require_usable(path, 'quality_check', datetime(2027, 1, 14, 18, 41, 10, tzinfo=timezone.utc))

    def test_unregistered_data_is_blocked_and_outside_paths_free(self):
        with self.assertRaises(ds.DataSourceError):
            ds.require_usable(ROOT / 'data/new_thing.csv', 'quality_check', NOW)
        self.assertTrue(ds.require_usable('/tmp/synthetic.csv', 'derived', NOW))

    def test_policy_flag_default_off(self):
        self.assertFalse(ds.derived_allowed())
        with self.assertRaises(ds.DataSourceError):
            ds.require_derived_allowed('x')

    def test_legacy_pipeline_entry_points_refuse(self):
        for script in ('src/09_content_strategy_engine.py', 'src/05_modeling.py', 'src/03_feature_engineering.py'):
            out = subprocess.run([sys.executable, str(ROOT / script)], capture_output=True, text=True, cwd=ROOT, timeout=120)
            self.assertNotEqual(out.returncode, 0, script)
            self.assertIn('DataSourceError', out.stderr, script)


if __name__ == '__main__':
    unittest.main()
