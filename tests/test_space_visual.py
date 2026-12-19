"""Space style v2: opt-in only, baseline output unchanged in behaviour, bigger/detailed bodies, lab is isolated."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'src' / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PE = _load('t_space_pe', '29_procedural_engine.py')
LAB = _load('t_space_lab', '35_space_visual_lab.py')
ORBIT = {'template': 'orbit_top', 'palette': 'indigo',
         'params': {'central': 'sun', 'orbiter': 'earth', 'central_radius': 0.08, 'orbiter_radius': 0.05}}
EARTH = {'template': 'phase_view', 'palette': 'indigo',
         'params': {'body': 'earth', 'light': 'fixed', 'angle_start': 0, 'angle_end': 0, 'spin_degrees': 220}}
SMALL = {'width': 72, 'height': 128, 'frames': 3, 'fps': 16}


def frames(spec, **extra):
    return list(PE.render_frames(spec, dict(SMALL, **extra), 3))


class TestSpaceStyleV2(unittest.TestCase):
    def test_default_is_off_and_state_resets(self):
        self.assertFalse(PE.STYLE['v2'])
        frames(EARTH, space_style='v2')
        self.assertFalse(PE.STYLE['v2'])
        self.assertFalse(PE.DETAIL['enabled'])
        a, b = frames(EARTH), frames(EARTH)
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(a, b)))

    def test_v2_deterministic_and_different_from_baseline(self):
        v1, v2 = frames(EARTH, space_style='v2'), frames(EARTH, space_style='v2')
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(v1, v2)))
        self.assertGreater(float(np.abs(v1[1].astype(int) - frames(EARTH)[1].astype(int)).mean()), 1.0)

    def test_earth_v2_maps_plausible(self):
        maps = PE._earth_v2_maps()
        land = 1 - maps['ocean']
        self.assertTrue(0.2 < float(land.mean()) < 0.4)            # ~30 % land
        self.assertTrue(0.05 < float(maps['clouds'].mean()) < 0.5)
        self.assertEqual(maps['albedo'].shape[-1], 3)

    def test_orbit_bodies_larger_in_v2(self):
        def bright_area(img):
            return float((img.astype(float).mean(axis=2) > 200).mean())
        w, h = 144, 256
        base = list(PE.render_frames(ORBIT, {'width': w, 'height': h, 'frames': 2, 'fps': 16}, 3))[0]
        v2 = list(PE.render_frames(ORBIT, {'width': w, 'height': h, 'frames': 2, 'fps': 16, 'space_style': 'v2'}, 3))[0]
        self.assertGreater(bright_area(v2), bright_area(base))   # the Sun disc is bigger and brighter

    def test_noise_coordinates_out_of_range_are_safe(self):
        x = np.array([-3.0, 0.0, 1.0, 5.0], np.float32)
        out = PE._value_noise3(x, x, x, 38, 1)
        self.assertTrue(np.all((out >= 0) & (out <= 1)))


class TestSpaceLab(unittest.TestCase):
    def test_scene_selection_and_params(self):
        scripts = {'Space': {'beats': [{'visual': {'engine': 'procedural', 'procedural': ORBIT}},
                                       {'visual': {'engine': 'ltx'}},
                                       {'visual': {'engine': 'procedural', 'procedural': {'template': 'signal_fronts'}}}]},
                   'X': {'beats': [{'visual': {'engine': 'flux', 'fallback_procedural': EARTH}}]}}
        sel = LAB.space_scenes(scripts)
        self.assertEqual([(s['topic'], s['beat']) for s in sel], [('Space', 0), ('X', 0)])
        p = LAB.variant_params({'width': 576, 'height': 1024, 'frames': 81, 'fps': 16}, frames=9)
        self.assertEqual((p['baseline']['width'], p['baseline']['height']), (p['space_v2']['width'], p['space_v2']['height']))
        self.assertNotIn('space_style', p['baseline'])
        self.assertEqual(p['space_v2']['space_style'], 'v2')

    def test_lab_writes_isolated_outputs_and_never_activates(self):
        profiles = (ROOT / 'config' / 'visual_profiles.json').read_text(encoding='utf-8')
        sg = type('SG', (), {'SHORT_SCRIPTS': {'Space': {'beats': [{'text': 'x', 'visual': {'engine': 'procedural', 'procedural': EARTH}}]}}})
        with tempfile.TemporaryDirectory() as td:
            out = LAB.run_lab(Path(td), frames=17, mods={'pe': PE, 'sg': sg, 'ql': _load('t_space_ql', '31_quality_lab.py')})
            rep = json.loads((out / 'report.json').read_text(encoding='utf-8'))
            self.assertFalse(rep['active_profile_changed'])
            self.assertFalse(rep['uploaded'])
            self.assertTrue(rep['same_resolution'])
            for name in ('Space_b0_baseline.mp4', 'Space_b0_space_v2.mp4', 'Space_b0_compare.mp4', 'Space_b0_compare.png',
                         'README.md', 'rating_form.csv'):
                self.assertTrue((out / name).is_file(), name)
            self.assertIn('qa_passed', rep['scenes'][0]['space_v2'])
        self.assertEqual(profiles, (ROOT / 'config' / 'visual_profiles.json').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
