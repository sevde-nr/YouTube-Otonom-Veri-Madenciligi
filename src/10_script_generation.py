from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import os
import re
import sys
import urllib.request
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parent))
from security_utils import require_local_url  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STRATEGY = ROOT / 'outputs' / 'strategy' / 'strategy_report.json'
OUT = ROOT / 'outputs' / 'content_generation'

BRIEFS = {
    'Technology': {
        'title': 'How does GPS know where you are?',
        'facts': [
            'GPS receivers estimate their position using signals from multiple satellites.',
            'Each satellite broadcasts information that allows the receiver to estimate signal travel time.',
            'Receiver position depends on accurate timing and distances to satellites.'
        ],
        'source_candidates': ['https://www.gps.gov/systems/gps/'],
        'hook': 'Your phone finds you from space. But how?',
        'closing': 'Next time you open a map, remember: timing is everything.'
    },
    'Space': {
        'title': 'Why does the Moon have phases?',
        'facts': [
            'The Moon reflects sunlight.',
            'We see different portions of its sunlit half as it orbits Earth.',
            'The lunar phase cycle repeats about every 29.5 days.'
        ],
        'source_candidates': ['https://science.nasa.gov/moon/moon-phases/'],
        'hook': 'The Moon changes shape every night. Or does it?',
        'closing': 'The Moon is not shrinking: our viewing angle is changing.'
    },
    'Science': {
        'title': 'Why is the sky blue?',
        'facts': [
            'Sunlight contains multiple visible wavelengths.',
            'Molecules in Earth’s atmosphere scatter shorter wavelengths more strongly than longer wavelengths.',
            'Scattered light from across the sky makes it appear blue during the day.'
        ],
        'source_candidates': ['https://spaceplace.nasa.gov/blue-sky/en/'],
        'hook': 'The sky looks blue. But the air is invisible. Why?',
        'closing': 'Sometimes the most beautiful colors come from scattered light.'
    },
    'Artificial Intelligence': {
        'title': 'How does an image classifier learn?',
        'facts': [
            'A supervised image classifier learns from labeled examples.',
            'Training adjusts model parameters to reduce prediction error on the training data.',
            'Testing on held-out examples helps estimate how well the model generalizes.'
        ],
        'source_candidates': ['https://developers.google.com/machine-learning/crash-course'],
        'hook': 'How can a computer tell a cat from a dog?',
        'closing': 'Good AI is not just about memorizing examples. It must generalize.'
    },
    'Geography': {
        'title': 'Why do we have time zones?',
        'facts': [
            'Earth rotates approximately once every 24 hours.',
            'Different longitudes face the Sun at different times.',
            'Time zones standardize clock time across regions.'
        ],
        'source_candidates': ['https://www.nist.gov/pml/time-and-frequency-division'],
        'hook': 'It is morning for you and midnight somewhere else. Why?',
        'closing': 'One planet, many local times.'
    },
    'General Knowledge': {
        'title': 'Why do leap years exist?',
        'facts': [
            'Earth takes about 365.24 days to orbit the Sun.',
            'Calendar years usually contain 365 days.',
            'Leap days help keep the calendar aligned with the seasons.'
        ],
        'source_candidates': ['https://science.nasa.gov/earth/'],
        'hook': 'Why does February sometimes get an extra day?',
        'closing': 'One extra day helps keep our calendar in step with the seasons.'
    }
}


WORD_RATE = 2.1

EXPANDED_SCENES = {
    'Technology': [
        'How does your phone know exactly where you are, when you are in a new place? The answer begins above your head.',
        'GPS uses signals sent by satellites orbiting Earth. Your phone listens to their broadcasts.',
        'Each satellite sends timing and orbital information. The receiver compares when signals were sent with when they arrived, estimating how long each one traveled.',
        'Because radio signals travel at a known speed, the receiver can estimate distances. With several satellites, it solves for your position and corrects its clock error.',
        'That little blue dot on your map comes from very precise timing and mathematics. The next time you navigate a new place, remember the satellites working overhead.'
    ],
    'Space': [
        'The Moon seems to change shape. Is part of it disappearing, or is something else happening?',
        'The Moon does not create its own visible light. Sunlight illuminates one half of it at a time, just as sunlight illuminates part of Earth.',
        'As the Moon travels around Earth, our viewing angle changes. From the ground, we see different amounts of the half that is lit by the Sun.',
        'That is why we see crescents, quarter moons, and full moons. Those shapes are called lunar phases, and they follow a repeating pattern.',
        'The cycle takes about twenty nine and a half days. So the Moon has not really changed shape. We are simply viewing its sunlight from new angles.'
    ],
    'Science': [
        'The sky looks blue on a clear day, even though the air around you is almost invisible. Where does all that blue color come from?',
        'Sunlight looks white, but it contains many different colors. Each visible color corresponds to light with a different wavelength.',
        'As sunlight travels through the atmosphere, tiny molecules scatter shorter wavelengths more strongly than longer wavelengths. Blue light is scattered in many directions.',
        'When you look away from the Sun, some of that scattered blue light reaches your eyes from other parts of the sky.',
        'That is why a clear daytime sky often looks blue. It is not blue paint above Earth. It is sunlight interacting with the atmosphere all around us.'
    ],
    'Artificial Intelligence': [
        'How can a computer see a picture and decide whether it shows a cat or dog? It starts by learning from examples.',
        'In supervised learning, we give an image classifier pictures paired with labels. The labels tell the system what each training example represents.',
        'During training, the model makes predictions and compares them with those labels. An optimization process adjusts its parameters to reduce the errors.',
        'But doing well on familiar pictures is not enough. We also evaluate the model on held out examples it did not use for training.',
        'If performance holds up on new examples, that is evidence the model can generalize. The goal is learning useful patterns rather than memorizing the training set.'
    ],
    'Geography': [
        'Why can it be morning in one country and the middle of the night somewhere else? Our clocks reflect the way Earth turns.',
        'Earth rotates approximately once every twenty four hours. As it rotates, different places face toward the Sun and then away from it.',
        'That means noon does not arrive everywhere at the same moment. Locations at different longitudes experience daylight at different times.',
        'To make everyday schedules practical, regions use time zones. Each zone standardizes clock time for the places that follow it.',
        'The boundaries are not always straight, and local rules can differ. But the central idea is simple: one rotating planet, with many local times.'
    ],
    'General Knowledge': [
        'Why does February sometimes have an extra day? The answer comes from a small mismatch between the calendar and the orbit of Earth.',
        'Most calendar years have three hundred sixty five days. But Earth takes about three hundred sixty five point two four days to travel around the Sun.',
        'That extra fraction may seem tiny. Yet if we ignored it year after year, calendar dates would slowly drift away from the seasons.',
        'Leap years help correct that drift by adding an extra day. In the calendar we commonly use, that extra day appears in February.',
        'So the unusual date is not random. It is a practical adjustment that helps keep our calendar aligned with the changing seasons.'
    ]
}


def word_count(text):
    return len(re.findall(r"\b[\w’'-]+\b", text))


def ollama_generate(brief, duration, model, url, min_words, max_words):
    url = require_local_url(url, 'Ollama')
    task = {
        'title': brief['title'], 'facts': brief['facts'], 'duration_seconds': duration,
        'min_words': min_words, 'max_words': max_words,
        'instructions': 'Produce exactly 5 short narration paragraphs in English separated by blank lines. Start with a hook, explain the supplied facts, end with a memorable conclusion. No extra factual claims, numbers or citations. Respect word bounds. Return narration only.'
    }
    payload = json.dumps({'model': model, 'stream': False, 'prompt': json.dumps(task, ensure_ascii=False), 'options': {'temperature': 0.2}}).encode('utf-8')
    req = urllib.request.Request(url.rstrip('/') + '/api/generate', data=payload, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=75) as res:
        return json.load(res)['response'].strip()


# Sentence priorities for EXPANDED_SCENES (same order as the sentences).
# 1 = essential explanation, 2 = supporting detail, 3 = elaboration.
# Shorter variants keep only lower priorities; the text itself is unchanged.
SENTENCE_PRIORITIES = {
    'Technology': [1, 3, 1, 3, 2, 1, 2, 1, 1, 3],
    'Space': [1, 1, 1, 2, 1, 2, 1, 3, 2, 3, 1],
    'Science': [1, 2, 1, 3, 1, 2, 1, 2, 3, 3],
    'Artificial Intelligence': [1, 2, 1, 3, 1, 2, 3, 1, 1, 3],
    'Geography': [1, 2, 1, 2, 2, 1, 1, 3, 3, 1],
    'General Knowledge': [1, 2, 1, 1, 3, 2, 1, 3, 3, 1],
}
DEFAULT_MAX_SCENE_SECONDS = 5.0


def split_sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.?!])\s+', text.strip()) if s.strip()]


def topic_sentences(topic):
    sentences = [s for paragraph in EXPANDED_SCENES[topic] for s in split_sentences(paragraph)]
    priorities = SENTENCE_PRIORITIES[topic]
    if len(sentences) != len(priorities):
        raise ValueError(f'{topic}: cumle sayisi ({len(sentences)}) ile oncelik sayisi ({len(priorities)}) uyusmuyor.')
    return list(zip(priorities, sentences))


def narration_variants(topic):
    """Return content variants from essential-only to full text (no new claims are created)."""
    pairs = topic_sentences(topic)
    variants = []
    for level in (1, 2, 3):
        chosen = [s for p, s in pairs if p <= level]
        variants.append({'level': level, 'sentences': chosen, 'words': word_count(' '.join(chosen))})
    return variants


def parse_band(band):
    match = re.fullmatch(r'\s*(\d+)\s*-\s*(\d+)\s*', str(band or ''))
    if not match:
        raise ValueError(f'Gecersiz sure bandi: {band!r}')
    low, high = int(match.group(1)), int(match.group(2))
    if not 0 < low <= high:
        raise ValueError(f'Gecersiz sure bandi: {band!r}')
    return low, high


def choose_variant(variants, low, high, word_rate=WORD_RATE):
    """Pick the variant closest to the band centre; report when content forces a different length."""
    min_words, max_words = int(low * word_rate + 0.999), int(high * word_rate)
    inside = [v for v in variants if min_words <= v['words'] <= max_words]
    centre = (min_words + max_words) / 2
    if inside:
        chosen = min(inside, key=lambda v: (abs(v['words'] - centre), v['words']))
        reason = 'within_strategy_band'
    elif variants[0]['words'] > max_words:
        chosen = variants[0]
        reason = 'content_minimum_exceeds_strategy_band'
    elif variants[-1]['words'] < min_words:
        chosen = variants[-1]
        reason = 'content_maximum_below_strategy_band'
    else:
        # The band lies between two variants: use the variant nearest to the band edges.
        gap = lambda v: min_words - v['words'] if v['words'] < min_words else v['words'] - max_words
        chosen = min(variants, key=lambda v: (gap(v), v['words']))
        reason = 'nearest_content_variant_outside_band'
    return chosen, reason, min_words, max_words


def split_long_sentence(sentence, max_words):
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    parts = max(2, -(-len(words) // max_words))
    size = -(-len(words) // parts)
    chunks, current = [], []
    for word in words:
        current.append(word)
        # Prefer to cut after punctuation once the chunk is reasonably full.
        if len(current) >= size or (len(current) >= size * 0.6 and word.endswith((',', ';', ':'))):
            chunks.append(' '.join(current))
            current = []
    if current:
        if chunks and len(current) < 3:
            chunks[-1] += ' ' + ' '.join(current)
        else:
            chunks.append(' '.join(current))
    return chunks


def group_scenes(sentences, max_scene_seconds, word_rate=WORD_RATE):
    """Group narration into scenes that each fit one generated shot (no looping needed)."""
    max_words = max(4, int(max_scene_seconds * word_rate))
    pieces = [piece for s in sentences for piece in split_long_sentence(s, max_words)]
    scenes, current = [], []
    for piece in pieces:
        candidate = current + [piece]
        if current and word_count(' '.join(candidate)) > max_words:
            scenes.append(' '.join(current))
            current = [piece]
        else:
            current = candidate
    if current:
        scenes.append(' '.join(current))
    return scenes


def make_draft(strategy, use_ollama=False, model='qwen3:8b', ollama_url='http://localhost:11434',
               max_scene_seconds=DEFAULT_MAX_SCENE_SECONDS):
    topic = strategy['topic']
    if topic not in BRIEFS:
        raise ValueError('Desteklenmeyen topic: ' + str(topic))
    if topic not in EXPANDED_SCENES:
        raise ValueError(f'{topic}: yalniz kisa (ses oncelikli) profil icin senaryosu var; uzun taslak yok.')
    if max_scene_seconds <= 0:
        raise ValueError('max_scene_seconds pozitif olmali.')
    brief = BRIEFS[topic]
    low, high = parse_band(strategy['duration_band_seconds'])
    variants = narration_variants(topic)
    chosen, reason, min_words, max_words = choose_variant(variants, low, high)
    sentences = chosen['sentences']
    mode = f'curated_priority_variant_level_{chosen["level"]}'
    if use_ollama:
        output = ollama_generate(brief, (low + high) // 2, model, ollama_url, min_words, max_words)
        suggested = [s.strip() for s in re.split(r'\n\s*\n', output) if s.strip()]
        if suggested and min_words <= word_count(' '.join(suggested)) <= max_words:
            sentences = [x for paragraph in suggested for x in split_sentences(paragraph)]
            mode, reason = 'ollama_draft', 'within_strategy_band'
        else:
            mode += '_ollama_fallback'
    narration = ' '.join(sentences)
    count = word_count(narration)
    expected_duration = round(count / WORD_RATE, 1)
    chunks = group_scenes(sentences, max_scene_seconds)
    scenes = []
    start = 0.0
    for i, content in enumerate(chunks):
        end = expected_duration if i == len(chunks) - 1 else round(start + expected_duration * word_count(content) / count, 2)
        scenes.append({'scene': i + 1, 'start_seconds': round(start, 2), 'end_seconds': round(end, 2),
                       'visual_prompt': 'Illustrate this idea without text overlays: ' + content,
                       'on_screen_text': content, 'status': 'visual_to_produce'})
        start = end
    warnings = [
        'Source URLs are candidates only, NOT checked or verified automatically.',
        'Narration, claims, visual assets and publication metadata require manual review.',
        'Duration estimated at 2.1 words per second; actual TTS duration must be measured before final rendering.',
        'Suggested publishing time is exploratory, not a validated prediction.'
    ]
    if reason != 'within_strategy_band':
        warnings.append(f'Duration decision: {reason}; strategy band {low}-{high}s, narration {expected_duration}s.')
    return {
        'schema_version': '1.1', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'topic': topic, 'title': brief['title'], 'language': 'en',
        'target_duration_seconds': expected_duration, 'target_duration_band': f'{low}-{high}',
        'duration_decision': {'strategy_band_seconds': f'{low}-{high}', 'reason': reason,
                              'variant_level': chosen['level'] if mode.startswith('curated') else None,
                              'variant_word_counts': {v['level']: v['words'] for v in variants},
                              'word_bounds': [min_words, max_words],
                              'max_scene_seconds': max_scene_seconds},
        'estimated_narration_seconds_at_2_1_wps': expected_duration, 'narration_word_count': count,
        'script_mode': mode, 'narration': narration, 'scenes': scenes,
        'source_candidates_not_automatically_checked': brief['source_candidates'],
        'claims_to_fact_check': brief['facts'], 'fact_check_status': 'NOT_VERIFIED',
        'publication_status': 'REQUIRES_HUMAN_APPROVAL',
        'suggested_publish_weekday_utc': strategy.get('weekday_utc'),
        'suggested_publish_hour_utc': strategy.get('hour_utc'),
        'strategy_caveat': 'Exploratory EDA only; no validated forecasts or optimal publishing time.',
        'metadata': {'description': brief['title'] + ' | Educational short video. Sources must be reviewed before publication.',
                     'hashtags': ['#Shorts', '#Education', '#' + re.sub(r'\W+', '', topic)]},
        'warnings': warnings
    }


# ------------------------------------------------------------------ short explainer profile
# Curated beats (no LLM). Each beat is one or two complete sentences with a priority
# (1 = essential, 2 = supporting, 3 = optional) and a structured visual spec used by 12 to
# build image/motion prompts. Shortening removes whole low-priority beats only; sentences
# are never cut and speech is never sped up.
PROFILES = ROOT / 'config' / 'production_profiles.json'

SHORT_SCRIPTS = {
    'Space': {
        'claims': [
            'The Moon does not change its physical shape; phases are a viewing-geometry effect.',
            'Sunlight illuminates about half of the Moon at any time.',
            'New moon: the Moon is roughly between Earth and the Sun, its lit side faces away from Earth.',
            'Full moon: the Moon is roughly opposite the Sun, its lit side faces Earth.',
            "Earth's shadow falls on the Moon only during a lunar eclipse, not during ordinary phases.",
            'The synodic (phase) cycle lasts about 29.5 days.'],
        'beats': [
            {'text': 'The Moon never changes shape.', 'priority': 1,
             'visual': {'shot': 'extreme_close', 'subject': 'a huge detailed gibbous Moon with sharp craters, filling most of the frame',
                        'setting': 'deep blue twilight sky with thin glowing clouds drifting in front of the Moon',
                        'lighting': 'bright sunlight on the lunar surface, soft blue ambient sky light',
                        'motion': 'thin clouds drift steadily across the face of the Moon while the camera rises slowly'}},
            {'text': 'Sunlight always covers half of it.', 'priority': 1,
             'visual': {'shot': 'medium', 'subject': 'the Moon in space with exactly one half brightly sunlit and the other half in darkness, a sharp day-night boundary',
                        'setting': 'the Sun as a bright glare at the edge of the frame', 'lighting': 'single strong light source from the side',
                        'motion': 'the camera slowly orbits the Moon while the lit half keeps facing the Sun',
                        'engine': 'procedural',
                        'procedural': {'template': 'lit_sphere', 'palette': 'dawn', 'params': {}}}},
            {'text': 'As it orbits Earth, we see that lit half from a changing angle.', 'priority': 1,
             'visual': {'shot': 'wide', 'subject': 'Earth and the Moon seen from high above, both half lit by sunlight from the same side',
                        'setting': 'black space with a faint curved orbital glow', 'lighting': 'sunlight from the left',
                        'motion': 'the Moon slowly moves along its curved orbit around Earth',
                        'engine': 'procedural',
                        'procedural': {'template': 'orbit_top', 'palette': 'indigo',
                                       'params': {'angle_start': 10, 'angle_end': 150, 'zoom_start': 0.95, 'zoom_end': 1.25,
                                                  'roll_degrees': 25, 'inset': True}}}},
            {'text': 'Between us and the Sun, the lit side faces away: new moon.', 'priority': 1,
             'visual': {'shot': 'close', 'subject': 'side view: the Moon moving into line between the Sun and Earth, its sunlit half facing away from Earth',
                        'setting': 'space, Sun glow on one side, inset shows the Moon seen from Earth shrinking to a dark new Moon',
                        'lighting': 'single distant light source',
                        'motion': 'the Moon moves along its orbit into the new moon position while the camera dollies in',
                        'engine': 'procedural',
                        'procedural': {'template': 'lineup', 'palette': 'teal', 'params': {'angle_start': 70, 'angle_end': 180}}}},
            {'text': 'Opposite the Sun, the whole lit side faces us: full moon.', 'priority': 1,
             'visual': {'shot': 'medium', 'subject': 'a large brilliant full Moon rising above a calm ocean horizon',
                        'setting': 'deep blue dusk sky, silhouetted coastline', 'lighting': 'moonlight reflecting on the water',
                        'motion': 'the full Moon rises slowly while gentle reflections ripple on the water'}},
            {'text': "It's not Earth's shadow; that only happens in a lunar eclipse.", 'priority': 2,
             'visual': {'shot': 'close', 'subject': 'a total lunar eclipse, the Moon glowing deep copper red inside Earth\'s shadow',
                        'setting': 'dense starfield', 'lighting': 'dim reddish refracted light',
                        'motion': 'the copper red Moon drifts slowly across the stars',
                        'engine': 'procedural',
                        'procedural': {'template': 'eclipse', 'palette': 'ember', 'params': {}}}},
            {'text': "It's all perspective, over about twenty nine and a half days.", 'priority': 3,
             'visual': {'shot': 'wide', 'subject': 'one large Moon going through its phases, waxing crescent to full to waning crescent, with a small orbit diagram',
                        'setting': 'space', 'lighting': 'sunlight whose direction follows the orbit',
                        'motion': 'the terminator sweeps across the Moon as it orbits',
                        'engine': 'procedural',
                        'procedural': {'template': 'phase_view', 'palette': 'violet', 'params': {'orbit_inset': True}}}},
        ]},
    'Technology': {
        'claims': [
            'GPS satellites broadcast signals that carry precise timing information.',
            'A receiver estimates signal travel time and converts it to distance using the known signal speed.',
            'With signals from four or more satellites a receiver solves for position and its own clock error.'],
        'beats': [
            {'text': 'Your phone finds you using clocks in space.', 'priority': 1,
             'visual': {'shot': 'close', 'subject': 'a hand holding a smartphone showing a glowing map',
                        'setting': 'night city street with satellites as tiny bright points in the sky above', 'lighting': 'screen glow and neon reflections',
                        'motion': 'the camera slowly pushes in toward the phone screen'}},
            {'text': 'GPS satellites constantly broadcast signals with precise time stamps.', 'priority': 1,
             'visual': {'shot': 'wide', 'subject': 'a GPS satellite with large solar panels above the curve of Earth',
                        'setting': 'Earth\'s blue atmosphere and clouds below', 'lighting': 'bright sunlight glinting on the panels',
                        'motion': 'the satellite glides slowly over Earth'}},
            {'text': 'Your phone measures how long each signal took to arrive.', 'priority': 1,
             'visual': {'shot': 'macro', 'subject': 'a smartphone antenna and circuit board with faint glowing wave pulses arriving',
                        'setting': 'dark background with soft bokeh', 'lighting': 'cool blue rim light',
                        'motion': 'soft light pulses travel along the circuit traces'}},
            {'text': 'Radio waves travel at a known speed, so time becomes distance.', 'priority': 1,
             'visual': {'shot': 'medium', 'subject': 'translucent spherical wavefronts expanding from a satellite through the atmosphere',
                        'setting': 'Earth\'s horizon below', 'lighting': 'subtle cyan glow',
                        'motion': 'the translucent wavefronts expand smoothly outward',
                        'engine': 'procedural',
                        'procedural': {'template': 'signal_fronts', 'palette': 'teal', 'params': {}}}},
            {'text': 'With four or more satellites, it solves for your position and its own clock error.', 'priority': 1,
             'visual': {'shot': 'aerial', 'subject': 'several satellites above a city with translucent spheres intersecting at one glowing point on a street',
                        'setting': 'city grid at dusk', 'lighting': 'warm city lights and cool sky',
                        'motion': 'the camera descends slowly toward the glowing intersection point'}},
            {'text': 'That blue dot is timing turned into geometry.', 'priority': 2,
             'visual': {'shot': 'extreme_close', 'subject': 'a pulsing blue location dot on a smartphone map',
                        'setting': 'shallow depth of field, city lights behind', 'lighting': 'screen glow',
                        'motion': 'the blue dot pulses gently while the map shifts slightly'}},
        ]},
    'Science': {
        'claims': [
            'Sunlight contains a range of visible wavelengths.',
            'Air molecules scatter shorter (blue) wavelengths much more strongly than longer (red) wavelengths (Rayleigh scattering).',
            'At sunset sunlight crosses more atmosphere, so more blue light is scattered out of the direct beam.'],
        'beats': [
            {'text': 'The air is invisible. So why is the sky blue?', 'priority': 1,
             'visual': {'shot': 'wide', 'subject': 'a vivid deep blue clear sky above a sharp mountain ridge',
                        'setting': 'alpine landscape', 'lighting': 'bright midday sun just outside the frame',
                        'motion': 'the camera tilts slowly up from the ridge into the blue sky'}},
            {'text': 'Sunlight contains every color of the rainbow.', 'priority': 1,
             'visual': {'shot': 'close', 'subject': 'a beam of sunlight passing through a glass prism and splitting into a rainbow spectrum',
                        'setting': 'dark studio surface', 'lighting': 'single hard light beam',
                        'motion': 'the prism rotates slowly and the spectrum shifts across the surface'}},
            {'text': 'Tiny air molecules scatter short blue wavelengths far more than red ones.', 'priority': 1,
             'visual': {'shot': 'macro', 'subject': 'light rays passing through a fine haze of tiny particles, blue light scattering in all directions while red light passes straight',
                        'setting': 'dark background', 'lighting': 'glowing blue and red light rays',
                        'motion': 'blue light scatters outward as the rays move forward'}},
            {'text': 'That scattered blue light reaches your eyes from every direction.', 'priority': 1,
             'visual': {'shot': 'medium', 'subject': 'a person on a grassy hilltop looking up at a vivid blue sky',
                        'setting': 'open countryside', 'lighting': 'soft daylight',
                        'motion': 'grass sways gently and the camera rises slowly'}},
            {'text': 'At sunset, light crosses more air, and more blue is scattered away, leaving reds and oranges.', 'priority': 2,
             'visual': {'shot': 'wide', 'subject': 'a fiery orange and red sunset over the ocean',
                        'setting': 'calm sea and distant clouds', 'lighting': 'low warm sun near the horizon',
                        'motion': 'the sun sinks slowly while waves roll in'}},
            {'text': 'Same sunlight, just a longer path.', 'priority': 3,
             'visual': {'shot': 'extreme_close', 'subject': 'the glowing disk of the setting sun touching the horizon',
                        'setting': 'heat shimmer over water', 'lighting': 'deep orange glow',
                        'motion': 'the sun disk slowly slips below the horizon'}},
        ]},
    'Artificial Intelligence': {
        'claims': [
            'A supervised image classifier learns from labeled example images.',
            'Training adjusts model parameters to reduce prediction error on training examples.',
            'Evaluation on held-out images estimates generalization.'],
        'beats': [
            {'text': 'How does a computer tell a cat from a dog?', 'priority': 1,
             'visual': {'shot': 'close', 'subject': 'a curious cat and a puppy side by side looking straight at the camera',
                        'setting': 'cozy living room, shallow depth of field', 'lighting': 'warm window light',
                        'motion': 'the cat and puppy turn their heads slightly, the camera pushes in slowly'}},
            {'text': 'It learns from thousands of labeled example photos.', 'priority': 1,
             'visual': {'shot': 'wide', 'subject': 'a huge wall made of many glowing photo tiles of cats and dogs',
                        'setting': 'dark modern room', 'lighting': 'glow from the photo wall',
                        'motion': 'the camera slides slowly along the glowing photo wall'}},
            {'text': 'Each guess is compared with the correct label, and the error is measured.', 'priority': 1,
             'visual': {'shot': 'medium', 'subject': 'an abstract neural network of glowing nodes where a few connections flare red',
                        'setting': 'deep dark blue space', 'lighting': 'neon node glow',
                        'motion': 'red pulses flow backward through the network connections'}},
            {'text': 'Training adjusts its internal numbers to shrink that error.', 'priority': 1,
             'visual': {'shot': 'macro', 'subject': 'close view of glowing network connections changing brightness',
                        'setting': 'dark background with bokeh', 'lighting': 'cyan and violet glow',
                        'motion': 'connections dim and brighten smoothly as they adjust'}},
            {'text': 'Then it is tested on new photos it has never seen.', 'priority': 1,
             'visual': {'shot': 'medium', 'subject': 'a camera lens in the foreground facing a single new photo of a cat on a laptop screen',
                        'setting': 'dim lab desk', 'lighting': 'screen glow',
                        'motion': 'the lens focus pulls slowly from the lens to the photo'}},
            {'text': 'Doing well there is evidence it learned patterns, not just memorized examples.', 'priority': 2,
             'visual': {'shot': 'wide', 'subject': 'glowing network lines forming the silhouette of a cat',
                        'setting': 'dark space', 'lighting': 'soft golden glow',
                        'motion': 'the glowing lines slowly assemble into the cat silhouette'}},
        ]},
    'Geography': {
        'claims': [
            'Earth rotates about once every 24 hours.',
            'Places at different longitudes face the Sun at different times.',
            'Time zones standardize clock time across regions; boundaries often follow political borders.'],
        'beats': [
            {'text': "It's breakfast here and midnight somewhere else.", 'priority': 1,
             'visual': {'shot': 'medium', 'subject': 'a city skyline glowing in warm sunrise light',
                        'setting': 'morning haze over rooftops', 'lighting': 'low golden sun',
                        'motion': 'the sunrise light slowly spreads across the buildings'}},
            {'text': 'Earth spins once about every twenty four hours, turning each place toward and away from the Sun.', 'priority': 1,
             'visual': {'shot': 'wide', 'subject': 'Earth from space with a sharp day-night boundary and city lights on the night side',
                        'setting': 'black space', 'lighting': 'sunlight from the left',
                        'motion': 'Earth rotates slowly, city lights moving into the night side',
                        'engine': 'procedural',
                        'procedural': {'template': 'phase_view', 'palette': 'indigo',
                                       'params': {'body': 'earth', 'light': 'fixed', 'angle_start': 0, 'angle_end': 0,
                                                  'spin_degrees': 220}}}},
            {'text': 'So the Sun rises at different moments in different places.', 'priority': 1,
             'visual': {'shot': 'aerial', 'subject': 'the line of sunrise sweeping across mountains and valleys',
                        'setting': 'high altitude view of a continent', 'lighting': 'dawn light meeting night shadow',
                        'motion': 'the sunrise line moves steadily across the landscape'}},
            {'text': 'Without a shared system, noon would differ from town to town.', 'priority': 2,
             'visual': {'shot': 'medium', 'subject': 'old town squares with tower clocks without numerals casting noon shadows',
                        'setting': 'historic European town', 'lighting': 'bright midday sun',
                        'motion': 'shadows shift slowly across the square'}},
            {'text': 'Time zones divide the world into regions that share one clock time.', 'priority': 1,
             'visual': {'shot': 'close', 'subject': 'a row of identical analog wall clocks without numerals showing different hand positions',
                        'setting': 'clean modern wall', 'lighting': 'soft studio light',
                        'motion': 'the clock hands sweep smoothly'}},
            {'text': 'One spinning planet, many local times.', 'priority': 1,
             'visual': {'shot': 'extreme_close', 'subject': 'the edge of Earth at the sunrise boundary with a bright sun flare',
                        'setting': 'thin blue atmosphere glow', 'lighting': 'sunrise flare',
                        'motion': 'the sun flare rises slowly over the curved horizon'}},
        ]},
    'General Knowledge': {
        'claims': [
            'Earth takes about 365.24 days to orbit the Sun.',
            'Common calendar years have 365 days; without correction dates drift relative to the seasons.',
            'Gregorian calendar: a leap day every four years, skipping century years not divisible by 400.'],
        'beats': [
            {'text': 'Why does February sometimes get a twenty ninth day?', 'priority': 1,
             'visual': {'shot': 'close', 'subject': 'blank paper calendar pages fluttering in the wind',
                        'setting': 'wooden desk by a window', 'lighting': 'warm morning light',
                        'motion': 'the blank pages flip slowly in the breeze'}},
            {'text': 'Earth takes about three hundred sixty five and a quarter days to orbit the Sun.', 'priority': 1,
             'visual': {'shot': 'wide', 'subject': 'Earth traveling along a faint glowing orbit around the Sun',
                        'setting': 'deep space', 'lighting': 'bright sunlight',
                        'motion': 'Earth moves slowly along its orbit',
                        'engine': 'procedural',
                        'procedural': {'template': 'orbit_top', 'palette': 'indigo',
                                       'params': {'central': 'sun', 'orbiter': 'earth', 'central_radius': 0.08,
                                                  'orbiter_radius': 0.05, 'angle_start': 0, 'angle_end': 150,
                                                  'zoom_start': 0.9, 'zoom_end': 1.25, 'roll_degrees': 35}}}},
            {'text': 'Our calendar year has only three hundred sixty five.', 'priority': 1,
             'visual': {'shot': 'medium', 'subject': 'an hourglass with the last grains of sand falling',
                        'setting': 'dark wooden table', 'lighting': 'single warm lamp',
                        'motion': 'sand falls slowly through the hourglass'}},
            {'text': 'That missing quarter day adds up, and the seasons would slowly drift.', 'priority': 1,
             'visual': {'shot': 'wide', 'subject': 'a single tree in a field changing from snowy winter to green summer',
                        'setting': 'open meadow', 'lighting': 'soft natural light',
                        'motion': 'snow melts and leaves grow as the season changes'}},
            {'text': 'Adding one day every four years keeps them in step.', 'priority': 1,
             'visual': {'shot': 'macro', 'subject': 'brass clockwork gears clicking precisely into alignment',
                        'setting': 'dark background', 'lighting': 'warm metallic highlights',
                        'motion': 'the gears turn and lock into place'}},
            {'text': 'Skipping a few century years fixes the leftover error.', 'priority': 2,
             'visual': {'shot': 'close', 'subject': 'a fine watchmaker tool adjusting a tiny gear',
                        'setting': 'watchmaker bench', 'lighting': 'focused lamp light',
                        'motion': 'the tool makes a tiny precise adjustment'}},
        ]},
}


LIBRARY = ROOT / 'content' / 'short_scripts_library.json'


def load_library(path=LIBRARY):
    """Curated script library (data, no LLM). Built-in topics are never overridden."""
    if not Path(path).is_file():
        return {}
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    out = {}
    for topic, entry in (data.get('scripts') or {}).items():
        if topic in BRIEFS or topic in SHORT_SCRIPTS:
            continue
        missing = [k for k in ('title', 'claims', 'beats', 'facts', 'source_candidates', 'hook', 'closing') if not entry.get(k)]
        if missing:
            raise ValueError(f'Kutuphane senaryosu eksik ({topic}): {missing}')
        out[topic] = entry
    return out


for _topic, _entry in load_library().items():
    BRIEFS[_topic] = {k: _entry[k] for k in ('title', 'facts', 'source_candidates', 'hook', 'closing')}
    SHORT_SCRIPTS[_topic] = {'claims': _entry['claims'], 'beats': _entry['beats'],
                             'category_id': _entry.get('category_id'), 'hashtags': _entry.get('hashtags')}

def load_profile(name=None, path=PROFILES):
    """Return (profile_name, profile) or (None, None) when no production profile is active."""
    if not Path(path).is_file():
        return None, None
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    name = name or cfg.get('active_profile')
    if not name:
        return None, None
    profile = cfg['profiles'][name]
    if profile.get('source') != 'user_production_constraint':
        raise ValueError(f'{name}: profil kaynagi user_production_constraint olmali.')
    if float(profile['hard_max_seconds']) <= 0 or int(profile['max_shorten_attempts']) < 0:
        raise ValueError(f'{name}: gecersiz hard_max_seconds / max_shorten_attempts.')
    return name, profile


def beats_to_scenes(beats, word_rate=WORD_RATE):
    """Provisional scenes (one per beat, estimated timing). 12 replaces timing with measured speech."""
    scenes, start = [], 0.0
    for i, beat in enumerate(beats):
        seconds = round(word_count(beat['text']) / word_rate, 2)
        scenes.append({'scene': i + 1, 'beat_index': beat['beat_index'], 'start_seconds': round(start, 2),
                       'end_seconds': round(start + seconds, 2), 'on_screen_text': beat['text'],
                       'visual': beat.get('visual'), 'priority': beat['priority'],
                       'visual_prompt': 'Illustrate this idea without text overlays: ' + beat['text'],
                       'status': 'visual_to_produce', 'timing_source': 'estimated'})
        start += seconds
    return scenes


def apply_beats(draft, beats):
    narration = ' '.join(b['text'] for b in beats)
    count = word_count(narration)
    estimate = round(count / WORD_RATE, 1)
    draft.update(beats=beats, narration=narration, narration_word_count=count,
                 estimated_narration_seconds_at_2_1_wps=estimate, target_duration_seconds=estimate,
                 scenes=beats_to_scenes(beats))
    return draft


def make_short_draft(strategy, profile_name, profile):
    """Audio-first draft under a USER production constraint; the decision-engine band is kept on record."""
    topic = strategy['topic']
    if topic not in SHORT_SCRIPTS:
        raise ValueError(f'{topic}: kisa format icin kuratorlu senaryo yok.')
    content = SHORT_SCRIPTS[topic]
    beats = [dict(b, beat_index=i) for i, b in enumerate(content['beats'])]
    low_w, high_w = profile['approx_words']
    draft = {
        'schema_version': '1.2', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'topic': topic, 'title': BRIEFS[topic]['title'], 'language': 'en', 'audio_first': True,
        'target_duration_band': '{}-{}'.format(*profile['target_seconds']),
        'production_constraint': {'profile': profile_name, **profile},
        'duration_decision': {
            'decision_engine_band_seconds': strategy.get('duration_band_seconds'),
            'planned_seconds': (min(float(strategy['planned_duration_seconds']), float(profile['hard_max_seconds']))
                                if strategy.get('planned_duration_seconds') else None),
            'planned_source': strategy.get('decision_type') if strategy.get('planned_duration_seconds') else None,
            'applied_constraint': 'user_production_constraint',
            'reason': 'user_short_explainer_profile',
            'note': ('Sure kullanici uretim kisitidir (hard max {}s); veri madenciligi modelinin ogrendigi '
                     'optimum degildir. Karar motoru bandi yalniz kayit icin tutulur.').format(profile['hard_max_seconds'])},
        'script_mode': 'curated_short_beats', 'beats_removed': [],
        'source_candidates_not_automatically_checked': BRIEFS[topic]['source_candidates'],
        'claims_to_fact_check': content['claims'], 'fact_check_status': 'NOT_VERIFIED',
        'publication_status': 'REQUIRES_HUMAN_APPROVAL',
        'suggested_publish_weekday_utc': strategy.get('weekday_utc'),
        'suggested_publish_hour_utc': strategy.get('hour_utc'),
        'strategy_caveat': 'Exploratory EDA only; no validated forecasts or optimal publishing time.',
        'metadata': {'description': BRIEFS[topic]['title'] + ' A short science explainer. Visuals: AI-generated images/video '
                                    'and procedural animation; narration: synthetic voice.',
                     'hashtags': content.get('hashtags') or ['#Shorts', '#Education', '#' + re.sub(r'\W+', '', topic)],
                     **({'category_id': content['category_id']} if content.get('category_id') else {})},
        'warnings': ['Source URLs are candidates only, NOT checked or verified automatically.',
                     'Narration, claims, visual assets and publication metadata require manual review.',
                     'Scene timing is provisional until real TTS audio is measured (audio-first step).'],
    }
    apply_beats(draft, beats)
    if not low_w <= draft['narration_word_count'] <= high_w:
        draft['warnings'].append(f"Kelime sayisi {draft['narration_word_count']} yaklasik aralik {low_w}-{high_w} disinda (kesin sinir degil).")
    return draft


def shorten_draft(draft):
    """Remove ONE whole low-priority beat (highest priority number, latest first). None if only essentials remain."""
    beats = draft.get('beats') or []
    candidates = [(b['priority'], i) for i, b in enumerate(beats) if b['priority'] > 1]
    if not candidates:
        return None
    _, index = max(candidates)
    removed = beats[index]
    new = json.loads(json.dumps(draft))
    new['beats_removed'] = list(draft.get('beats_removed', [])) + [{'text': removed['text'], 'priority': removed['priority']}]
    return apply_beats(new, [b for i, b in enumerate(beats) if i != index])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic', choices=list(BRIEFS),
                        help='Yalnizca dogrulama: strateji raporu bu konu icin uretilmis olmali.')
    parser.add_argument('--strategy', type=Path, default=STRATEGY,
                        help='Karar girdisi (varsayilan eski strateji raporu; prepare 27 karar motorunun ciktisini verir)')
    parser.add_argument('--max-scene-seconds', type=float, default=DEFAULT_MAX_SCENE_SECONDS)
    parser.add_argument('--profile', default=None, help='config/production_profiles.json profil adi (varsayilan: active_profile)')
    parser.add_argument('--no-profile', action='store_true', help='Uretim profili kullanma; yalniz karar motoru bandi')
    parser.add_argument('--ollama', action='store_true')
    parser.add_argument('--model', default='qwen3:8b')
    parser.add_argument('--ollama-url', default='http://localhost:11434')
    args = parser.parse_args()
    if not args.strategy.exists():
        raise SystemExit(f'Strateji/karar girdisi bulunamadi: {args.strategy}')
    strategy = json.loads(args.strategy.read_text(encoding='utf-8'))
    # The strategy report is the decision source. --topic must not silently replace
    # its duration band or publishing time with hard-coded values.
    if args.topic and args.topic != strategy.get('topic'):
        raise SystemExit(f"Strateji raporu '{strategy.get('topic')}' icin uretilmis; --topic {args.topic} ile uyusmuyor. "
                         f"Once 09_content_strategy_engine.py --topic {args.topic} calistir.")
    if not strategy.get('topic') or not strategy.get('duration_band_seconds'):
        raise SystemExit('Strateji raporunda topic veya duration_band_seconds eksik.')
    profile_name, profile = (None, None) if args.no_profile else load_profile(args.profile)
    if profile:
        if args.ollama:
            raise SystemExit('Kisa format profili kuratorlu senaryo kullanir; --ollama ile birlikte kullanilamaz.')
        draft = make_short_draft(strategy, profile_name, profile)
    else:
        draft = make_draft(strategy, args.ollama, args.model, args.ollama_url, args.max_scene_seconds)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'video_script_draft.json'
    path.write_text(json.dumps(draft, indent=2, ensure_ascii=False), encoding='utf-8')
    (OUT / 'narration.txt').write_text(draft['narration'] + '\n', encoding='utf-8')
    print('Konu:', draft['topic'])
    print('Baslik:', draft['title'])
    print('Sure karari:', draft['duration_decision']['reason'], '| bant', draft['target_duration_band'],
          '| karar motoru bandi', draft['duration_decision'].get('decision_engine_band_seconds', draft['target_duration_band']))
    print('Kelime:', draft['narration_word_count'], '| Sahne:', len(draft['scenes']))
    if draft.get('audio_first'):
        print('Tahmini okuma suresi (sn, 2.1 kelime/sn varsayimi, kalibre degil):',
              draft['estimated_narration_seconds_at_2_1_wps'], '| kesin sure gercek sesten olculur')
    else:
        print('Tahmini okuma suresi (sn):', draft['estimated_narration_seconds_at_2_1_wps'])
    print('Kaynak dogrulamasi:', draft['fact_check_status'])
    print('Yayin durumu:', draft['publication_status'])
    print('Cikti:', path)


if __name__ == '__main__':
    main()
