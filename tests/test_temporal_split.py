"""37 temporal_channel_split: the gap is purged from the end of the EARLIER part, so a dense recent tail
(18 Ara real data: train 1627, val 248, test 0) still yields a chronological, gap-separated, channel-disjoint test."""
import importlib.util
import unittest
from datetime import timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('rd_split_t', ROOT / 'src' / '37_real_dm.py')
RD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RD)


def frame(spans, channels=None):
    """spans: [(n_rows, hours)] consecutive blocks; one channel per row unless channels given."""
    start = pd.Timestamp('2026-12-14T12:00:00Z')
    times = []
    for n, hours in spans:
        times += [start + pd.Timedelta(hours=hours) * (i / n) for i in range(n)]
        start = times[-1] + pd.Timedelta(minutes=1)
    n = len(times)
    return pd.DataFrame({'published_at': times, 'video_id': [f'v{i}' for i in range(n)],
                         'channel_id': channels or [f'c{i}' for i in range(n)]})


class TestTemporalSplit(unittest.TestCase):
    def check(self, X, parts, info):
        t = X['published_at']
        gap = timedelta(hours=RD.GAP_HOURS)
        self.assertTrue(RD.assert_disjoint(X, parts))
        self.assertGreaterEqual(t[parts['val']].min(), t[parts['train']].max() + gap)
        self.assertGreaterEqual(t[parts['test']].min(), t[parts['val']].max() + gap)
        self.assertEqual(info['method'], 'purged_boundaries')

    def test_dense_recent_tail_keeps_test(self):
        # last 20% published within 4 h: the old rule (gap cut from the start of test) left test empty
        X = frame([(600, 48), (200, 12), (200, 4)])
        parts, info = RD.temporal_channel_split(X)
        self.check(X, parts, info)
        order = X['published_at'].sort_values(kind='stable').index
        self.assertEqual(list(parts['test']), list(order[800:]))  # the newest 20% stay the test set, untouched
        self.assertGreaterEqual(len(parts['val']), 30)
        self.assertGreater(info['purged_for_gap']['val'], 0)

    def test_dense_validation_recovers_with_adaptive_boundary(self):
        X = frame([(600, 48), (200, 3), (200, 3)])
        parts, info = RD.temporal_channel_split(X)

        self.check(X, parts, info)
        self.assertTrue(info['adaptive_boundary'])
        self.assertGreaterEqual(min(map(len, parts.values())), 30)

        order = X['published_at'].sort_values(kind='stable').index
        self.assertEqual(list(parts['test']), list(order[800:]))

    def test_impossible_split_still_fails_loudly(self):
        X = frame([(1000, 3)])

        with self.assertRaises(ValueError) as cm:
            RD.temporal_channel_split(X)

        self.assertIn('No valid temporal split', str(cm.exception))

    def test_channel_overlap_removed_from_later_parts(self):
        chans = [f'c{i}' for i in range(1000)]
        chans[950] = chans[10]    # a test-period video from a training channel
        chans[700] = chans[20]    # a validation-period video from a training channel
        X = frame([(600, 48), (200, 24), (200, 24)], chans)
        parts, info = RD.temporal_channel_split(X)
        self.check(X, parts, info)
        self.assertNotIn(950, set(parts['test']))
        self.assertNotIn(700, set(parts['val']))
        self.assertEqual(info['channel_overlap_removed'], {'val': 1, 'test': 1})


if __name__ == '__main__':
    unittest.main()
