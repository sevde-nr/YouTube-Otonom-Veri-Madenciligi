"""Video engine adapters: workflow injection, deterministic seeds, attempt cap (no GPU, fake ComfyUI)."""
import json
import tempfile
import unittest
from pathlib import Path

from _helpers import ROOT, load

ve = load('video_engines', 'src/24_video_engines.py')


class FakeComfy:
    def __init__(self):
        self.submitted = []

    def upload_image(self, server, path):
        return 'up_' + Path(path).name

    def submit_workflow(self, server, wf):
        self.submitted.append(wf)
        return 'pid1'

    def wait_for_video(self, server, pid, timeout):
        return {'filename': 'x.mp4'}

    def download_video(self, server, info, out):
        Path(out).write_bytes(b'fake')


class TestVideoEngines(unittest.TestCase):
    def setUp(self):
        self.cfg = ve.load_config()
        self.tpl = json.loads((ROOT / 'workflows/ltx_i2v_576x1024.json').read_text(encoding='utf-8-sig'))

    def test_default_is_not_wan_and_config_guard(self):
        self.assertEqual(self.cfg['default_engine'], 'ltx_i2v')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'c.json'
            p.write_text(json.dumps(dict(self.cfg, default_engine='wan_i2v')), encoding='utf-8')
            with self.assertRaises(ValueError):
                ve.load_config(p)

    def test_ltx_injection(self):
        params = dict(self.cfg['engines']['ltx_i2v']['params'])
        wf = ve.LTXImageToVideo().prepare(self.tpl, 'img.png', 'POS', 'NEG', 123, params, 'pref')
        by = {n['class_type']: n['inputs'] for n in wf.values()}
        self.assertEqual(by['LoadImage']['image'], 'img.png')
        self.assertEqual((by['LTXVImgToVideo']['width'], by['LTXVImgToVideo']['height'], by['LTXVImgToVideo']['length']), (576, 1024, 81))
        self.assertEqual(by['SamplerCustom']['noise_seed'], 123)
        self.assertEqual(by['LTXVConditioning']['frame_rate'], 16.0)
        self.assertEqual(by['CreateVideo']['fps'], 16.0)
        texts = sorted(n['inputs']['text'] for n in wf.values() if n['class_type'] == 'CLIPTextEncode')
        self.assertEqual(texts, ['NEG', 'POS'])
        self.assertNotEqual(self.tpl, wf)   # template not mutated
        self.assertEqual(json.loads((ROOT / 'workflows/ltx_i2v_576x1024.json').read_text(encoding='utf-8-sig')), self.tpl)

    def test_rejects_editor_format_and_missing_nodes(self):
        with self.assertRaises(ValueError):
            ve.LTXImageToVideo().validate({'nodes': []})
        broken = {k: v for k, v in self.tpl.items() if v['class_type'] != 'LTXVScheduler'}
        with self.assertRaises(ValueError):
            ve.LTXImageToVideo().validate(broken)

    def test_seed_is_deterministic_and_changes_per_attempt(self):
        a = ve.scene_seed('k', 3, 1)
        self.assertEqual(a, ve.scene_seed('k', 3, 1))
        self.assertNotEqual(a, ve.scene_seed('k', 3, 2))
        self.assertNotEqual(a, ve.scene_seed('k', 4, 1))

    def test_generate_scene_report_and_attempt_cap(self):
        scene = {'scene_id': 2, 'video_prompt_en': 'satellite orbit'}
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / 'scene_02.png'
            img.write_bytes(b'png')
            out = Path(tmp) / 'scene_02.mp4'
            fake = FakeComfy()
            rep = ve.generate_scene('ltx_i2v', self.cfg, scene, img, out, 'key', 1, 'http://127.0.0.1:8188', comfy=fake)
            self.assertEqual(rep['expected_clip_seconds'], 5.062)
            self.assertTrue(out.with_suffix('.json').exists())
            self.assertEqual(rep['negative_prompt'], self.cfg['default_negative_prompt'])  # plan has no negative prompt
            with self.assertRaises(RuntimeError):
                ve.generate_scene('ltx_i2v', self.cfg, scene, img, out, 'key', 4, 'http://127.0.0.1:8188', comfy=fake)

    def test_estimate_uses_previous_measurement(self):
        e = ve.estimate(self.cfg, 'ltx_i2v', 6)
        self.assertAlmostEqual(e['estimated_total_minutes'], 4.2, places=1)


if __name__ == '__main__':
    unittest.main()
