"""Fireflies failure (2026-12-17): tiny subject in a dark scene -> pre-check 'subject too small / too dark'.
Planning adapts framing + lighting; retries rewrite the prompt by cause; an unrecoverable scene stops GPU use.
QA thresholds are NOT changed (asserted)."""
import json
import unittest

from _helpers import ROOT, load

planner = load('planner_small_t', 'src/12_scene_visual_planner.py')
flux = load('flux_small_t', 'src/13_visual_asset_generator.py')


class TestSmallSubject(unittest.TestCase):
    def test_fireflies_beats_get_macro_framing_and_no_night(self):
        lib = json.loads((ROOT / 'content' / 'short_scripts_library.json').read_text(encoding='utf-8'))['scripts']
        prev = None
        for beat in lib['Fireflies']['beats']:
            spec, note = planner.adapt_small_subject(beat['visual'], prev)
            if planner.SMALL_SUBJECT.search(beat['visual']['subject']):
                self.assertIn(spec['shot'], ('macro', 'extreme_close'))
                self.assertNotEqual(spec['shot'], prev)
                text = ' '.join(spec[k] for k in ('subject', 'setting', 'lighting')).lower()
                self.assertNotRegex(text, r'\bnight\b|\bdark\b|faint moonlight')
            prev = spec['shot']

    def test_non_small_subjects_unchanged(self):
        spec = {'shot': 'wide', 'subject': 'a huge lightning bolt over a dark plain at night', 'setting': 'prairie',
                'lighting': 'flash', 'motion': 'm'}
        out, note = planner.adapt_small_subject(spec)
        self.assertIsNone(note)
        self.assertEqual(out, spec)

    def test_recovery_prompt_is_rewritten_by_cause(self):
        base = 'Medium shot of a single firefly over a pond at night, dark reeds. Faint moonlight.'
        small_dark = flux.recovery_prompt(base, ['ana nesne cok kucuk (alan 0.004 < 0.03)',
                                                 'goruntunun neredeyse tamami karanlik (oran 0.99)'], 1)
        self.assertTrue(small_dark.startswith('Extreme macro close-up of'))
        self.assertNotRegex(small_dark.lower(), r'\bnight\b|\bdark\b|faint moonlight')
        only_small = flux.recovery_prompt(base, ['ana nesne cok kucuk (alan 0.02 < 0.03)'], 2)
        self.assertIn('night', only_small)  # darkness kept when it was not the measured problem
        self.assertIn('Only ONE main subject', only_small)

    def test_precheck_thresholds_unchanged(self):
        cfg = json.loads((ROOT / 'config' / 'scene_qa.json').read_text(encoding='utf-8'))['image_precheck']
        self.assertEqual((cfg['subject_area_min'], cfg['dark_ratio_max'], cfg['contrast_min']), (0.03, 0.95, 12))


if __name__ == '__main__':
    unittest.main()
