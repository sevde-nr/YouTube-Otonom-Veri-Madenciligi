"""Network/GPU-free tests for research helpers and the ComfyUI motion adapter (current Wan API)."""
import copy
import tempfile
import unittest
from pathlib import Path

from _helpers import load

research = load('v5research', 'src/16_live_youtube_research.py')
motion = load('v5motion', 'src/17_comfy_motion_batch.py')
auto = load('v5auto', 'auto_shorts.py')


def wan_template():
    return {
        '3': {'class_type': 'KSampler', 'inputs': {'seed': 1}},
        '6': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'old positive'}},
        '7': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'old negative'}},
        '8': {'class_type': 'VAEDecode', 'inputs': {}},
        '50': {'class_type': 'WanImageToVideo', 'inputs': {}},
        '52': {'class_type': 'LoadImage', 'inputs': {'image': 'old.png'}},
        '55': {'class_type': 'CreateVideo', 'inputs': {}},
        '56': {'class_type': 'SaveVideo', 'inputs': {'filename_prefix': 'video/ComfyUI'}},
        '58': {'class_type': 'UnetLoaderGGUF', 'inputs': {}},
    }


class TestResearch(unittest.TestCase):
    def test_iso_duration(self):
        self.assertEqual(research.iso_seconds('PT1M25S'), 85)
        self.assertEqual(research.iso_seconds('PT59S'), 59)
        self.assertEqual(research.iso_seconds('PT2H'), 7200)
        self.assertIsNone(research.iso_seconds('bad'))

    def test_ranking(self):
        angle, scores = research.choose([{'title': 'Satellite signals guide navigation receivers',
                                          'lifetime_views_per_day': 2500}])
        self.assertEqual(angle, 'satellite_signals')
        self.assertGreater(scores['satellite_signals'], 0)


class TestMotionAdapter(unittest.TestCase):
    def test_rejects_editor_format(self):
        with self.assertRaises(ValueError):
            motion.validate_workflow({'nodes': []})

    def test_rejects_missing_nodes(self):
        broken = wan_template()
        del broken['58']
        with self.assertRaises(ValueError):
            motion.validate_workflow(broken)

    def test_accepts_complete_template(self):
        motion.validate_workflow(wan_template())

    def test_prepare_injects_without_mutating_template(self):
        template = wan_template()
        original = copy.deepcopy(template)
        out = motion.prepare_workflow(template, 'new.png', 'satellite moves', 'watermark', 3)
        self.assertEqual(out['52']['inputs']['image'], 'new.png')
        self.assertEqual(out['6']['inputs']['text'], 'satellite moves')
        self.assertEqual(out['7']['inputs']['text'], 'watermark')
        self.assertEqual(out['56']['inputs']['filename_prefix'], 'video/AutoShorts_Wan_scene_03')
        self.assertEqual(template, original)

    def test_empty_negative_keeps_template_negative(self):
        out = motion.prepare_workflow(wan_template(), 'a.png', 'pos', '   ', 1)
        self.assertEqual(out['7']['inputs']['text'], 'old negative')


class TestApprovalGate(unittest.TestCase):
    def test_approval_fails_without_files(self):
        with tempfile.TemporaryDirectory() as d:
            saved = auto.VIDEO, auto.DRAFT, auto.REPORT
            try:
                auto.VIDEO, auto.DRAFT, auto.REPORT = Path(d) / 'v.mp4', Path(d) / 's.json', Path(d) / 'r.json'
                with self.assertRaises(RuntimeError):
                    auto.check_video()
            finally:
                auto.VIDEO, auto.DRAFT, auto.REPORT = saved


if __name__ == '__main__':
    unittest.main()
