
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import comfy_runtime as cr


class TestComfyShutdown(unittest.TestCase):

    def setUp(self):
        self.info = {
            'server': 'http://127.0.0.1:8188',
            'owned': True,
            'pid': 12345
        }
        self.state = {'pid': 12345, 'closed_at': None}
        self.cfg = {'close_after_run': True}
        self.kill = Mock()
        self.post = Mock()
        self.get = Mock()
        self.sleep = Mock()

    def run_shutdown(self, empty, alive, cleanup=False,
                     server_alive=False):
        with patch.object(cr, 'read_state', return_value=self.state), \
             patch.object(cr, 'write_state') as write, \
             patch.object(cr, 'owned_alive', side_effect=alive), \
             patch.object(cr, 'queue_empty', side_effect=empty), \
             patch.object(cr, 'server_alive', return_value=server_alive):
            result = cr.shutdown(
                self.info, cfg=self.cfg,
                get=self.get, kill=self.kill,
                sleep=self.sleep,
                cleanup_failed=cleanup,
                post=self.post
            )
            return result, write

    def test_verified_shutdown(self):
        result, write = self.run_shutdown(
            [True, True], [True, True, False]
        )
        self.assertEqual(result, 'closed')
        self.kill.assert_called_once_with(12345)
        write.assert_called_once()

    def test_failed_kill_not_reported_closed(self):
        result, write = self.run_shutdown(
            [True, True], [True] * 12
        )
        self.assertEqual(result, 'shutdown_unverified_left_running')
        write.assert_not_called()

    def test_external_process_not_killed(self):
        self.info['owned'] = False
        result, write = self.run_shutdown([], [])
        self.assertEqual(result, 'not_owned_left_running')
        self.kill.assert_not_called()
        self.post.assert_not_called()
        write.assert_not_called()

    def test_foreign_queue_not_touched(self):
        self.get.return_value = {
            'queue_running': [[1, 'foreign', {}]],
            'queue_pending': []
        }
        result, write = self.run_shutdown(
            [False], [True], cleanup=True
        )
        self.assertEqual(result, 'foreign_queue_left_running')
        self.kill.assert_not_called()
        self.post.assert_not_called()
        write.assert_not_called()

    def test_own_queue_cleanup(self):
        self.get.return_value = {
            'queue_running': [],
            'queue_pending': [[1, 'ours', {
                '9': {'inputs': {
                    'filename_prefix': 'AutoShorts_FLUX_scene_01'
                }}
            }]]
        }
        result, write = self.run_shutdown(
            [False, True, True],
            [True, True, False],
            cleanup=True
        )
        self.assertEqual(result, 'closed')
        self.post.assert_called_once_with(
            self.info['server'] + '/queue',
            {'delete': ['ours']}
        )
        self.kill.assert_called_once_with(12345)

    def test_unreadable_queue_not_killed(self):
        self.get.side_effect = OSError('offline')
        result, write = self.run_shutdown(
            [False], [True], cleanup=True
        )
        self.assertEqual(result, 'queue_cleanup_failed_left_running')
        self.kill.assert_not_called()
        write.assert_not_called()

    def test_changed_process_not_killed(self):
        result, write = self.run_shutdown(
            [True], [True, False]
        )
        self.assertEqual(result, 'owned_process_gone_or_changed')
        self.kill.assert_not_called()
        write.assert_not_called()


if __name__ == '__main__':
    unittest.main()
