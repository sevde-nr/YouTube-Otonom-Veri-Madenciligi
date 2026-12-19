"""Read-only legacy retention audit: classification and no-modification guarantee."""
import hashlib
import tarfile
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from _helpers import load

audit = load('retention_audit', 'src/21_data_retention_audit.py')
NOW = datetime(2026, 12, 15, tzinfo=timezone.utc)


def digest(root):
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(root).rglob('*')) if p.is_file()}


class TestRetentionAudit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / 'data' / 'raw').mkdir(parents=True)
        (self.root / 'data' / 'prospective').mkdir(parents=True)
        (self.root / 'outputs' / 'eda').mkdir(parents=True)
        (self.root / 'data' / 'raw' / 'old.csv').write_text(
            'video_id,title,view_count,collected_at\na,x,5,2026-10-06T11:00:00+00:00\nb,y,6,2026-10-10T10:00:00\n', encoding='utf-8')
        (self.root / 'data' / 'raw' / 'fresh.csv').write_text(
            'video_id,view_count,collected_at\na,5,2026-12-10T00:00:00Z\n', encoding='utf-8')
        (self.root / 'data' / 'prospective' / 'managed.csv').write_text('video_id\na\n', encoding='utf-8')
        (self.root / 'outputs' / 'eda' / 'summary.csv').write_text('topic,median\nSpace,3\n', encoding='utf-8')
        (self.root / '_backups').mkdir()
        with tarfile.open(self.root / '_backups' / 'b.tar.gz', 'w:gz') as tar:
            tar.add(self.root / 'data' / 'raw' / 'old.csv', arcname='proj/data/raw/old.csv')

    def tearDown(self):
        self.tmp.cleanup()

    def test_classification_and_read_only(self):
        before = digest(self.root)
        report = audit.audit(self.root, NOW)
        self.assertEqual(digest(self.root), before)
        files = {f['path'].replace('\\', '/'): f for f in report['files']}
        self.assertNotIn('data/prospective/managed.csv', files)
        old = files['data/raw/old.csv']
        self.assertEqual(old['status'], 'expired_strict_30d')
        self.assertEqual(old['oldest_fetch_age_days'], 69)
        self.assertEqual(old['distinct_video_ids'], 2)
        self.assertEqual(old['kind'], 'raw_or_joined_api_data')
        self.assertEqual(files['data/raw/fresh.csv']['status'], 'within_30d')
        self.assertEqual(files['outputs/eda/summary.csv']['kind'], 'derived_aggregate_or_model_output')
        self.assertEqual(report['archives'][0]['status'], 'backup_contains_legacy_api_data')


if __name__ == '__main__':
    unittest.main()
