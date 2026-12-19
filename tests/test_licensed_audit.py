"""Licensed dataset audit: gate (quality_check only), integrity check, horizon/short-form rules, no training opened."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _helpers import ROOT, load  # noqa: E402

sys.path.insert(0, str(ROOT / 'src'))
import data_sources  # noqa: E402

AUD = load('t_lic_audit', 'src/36_licensed_data_audit.py')


def registry(training=False):
    purposes = ['quality_check'] + (['derived'] if training else [])
    return {'blocked': [], 'policy': {'derived_metrics_allowed': False}, 'sources': [
        {'path': 'data/licensed/zenodo_14602718/videos_labeled.csv', 'expires_at': '2099-01-01T00:00:00Z',
         'allowed_purposes': purposes, 'derived_use_allowed': training},
        {'path': 'data/licensed/hf_sushan98_cc15k/metadata.csv', 'expires_at': '2099-01-01T00:00:00Z',
         'allowed_purposes': purposes, 'derived_use_allowed': training}]}


def write_source(root, name, fname, df):
    d = root / 'data' / 'licensed' / name
    d.mkdir(parents=True)
    p = d / fname
    df.to_csv(p, index=False)
    b = p.read_bytes()
    (d / 'SOURCE.json').write_text(json.dumps({'url': 'u', 'license': 'CC-BY-4.0', 'downloaded_at': 't',
                                               'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}), encoding='utf-8')
    return p


def zenodo_df(n=6):
    rows = []
    for i in range(n):
        r = {'video_id': f'v{i % 5}', 'title': 't', 'subscribers': 1000, 'channel_title': f'c{i % 3}', 'category': 'Education',
             'duration': 61 + 50 * i, 'blacklisted': None}
        r.update({f'day{k}': 10 * (k + 1) + i for k in range(20)})
        rows.append(r)
    rows[0]['day5'] = 0  # one non-monotonic series
    return pd.DataFrame(rows)


def hf_df():
    return pd.DataFrame({'video_id': ['a', 'b', 'c'], 'title': ['x'] * 3, 'channel_name': ['k'] * 3, 'channel_id': ['k'] * 3,
                         'category': ['science'] * 3, 'duration_seconds': [30, 120, 600], 'language': ['en'] * 3,
                         'upload_date': ['2024-10-11', '2025-10-11', '2026-10-11'], 'view_count': [5, 6, 7]})


class TestLicensedAudit(unittest.TestCase):
    def test_real_registry_keeps_training_closed(self):
        reg = data_sources.load_registry()
        lic = [s for s in reg['sources'] if s['path'].startswith('data/licensed/') and s['path'].endswith('.csv')]
        self.assertEqual(len(lic), 2)
        for s in lic:
            self.assertEqual(s['allowed_purposes'], ['quality_check'])
            self.assertFalse(s['derived_use_allowed'])
            with self.assertRaises(data_sources.DataSourceError):
                data_sources.require_usable(ROOT / s['path'], 'derived', registry=reg)
        self.assertFalse(reg['policy']['derived_metrics_allowed'])

    def test_audit_zenodo_and_hf(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            write_source(root, 'zenodo_14602718', 'videos_labeled.csv', zenodo_df())
            write_source(root, 'hf_sushan98_cc15k', 'metadata.csv', hf_df())
            rep = AUD.build(root, registry(False))
            z, h = rep['sources']
            self.assertTrue(z['provenance']['integrity_ok'])
            self.assertEqual(z['structure']['duplicate_key_rows'], 1)
            self.assertEqual(z['structure']['all_missing_columns'], ['blacklisted'])
            self.assertEqual(z['short_form']['le_60s'], 0)
            hz = z['horizons']
            self.assertTrue(hz['time_series'])
            self.assertFalse(hz['temporal_split_possible'])
            self.assertEqual(hz['nonmonotonic_rows'], 1)
            self.assertTrue(hz['h24'].startswith('day0'))
            self.assertTrue(hz['h168'].startswith('day6'))
            self.assertIn('day0..day19', z['post_publication_never_features'])
            self.assertFalse(h['horizons']['time_series'])
            self.assertEqual(h['horizons']['h168'], 'olusturulamaz')
            self.assertTrue(h['dates']['upload_date']['granularity_suspect'])
            self.assertFalse(any(d['learnable'] for d in h['learnable_decisions']))
            self.assertFalse({d['decision']: d['learnable'] for d in z['learnable_decisions']}['yayin_zamani'])
            self.assertFalse(rep['merge_recommended'])
            self.assertIn('KAPALI', z['compliance']['training_permission'])

    def test_tampered_file_is_not_used(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = write_source(root, 'zenodo_14602718', 'videos_labeled.csv', zenodo_df())
            p.write_text(p.read_text() + 'x\n')
            s = AUD.build(root, registry(False))['sources'][0]
            self.assertFalse(s['provenance']['integrity_ok'])
            self.assertIn('error', s)
            self.assertNotIn('structure', s)

    def test_unregistered_file_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            write_source(root, 'zenodo_14602718', 'videos_labeled.csv', zenodo_df())
            with self.assertRaises(data_sources.DataSourceError):
                AUD.build(root, {'blocked': [], 'sources': [], 'policy': {}})


if __name__ == '__main__':
    unittest.main()
