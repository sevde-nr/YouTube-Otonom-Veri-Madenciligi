from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import os
import re
import urllib.request
import urllib.error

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
    task = {
        'title': brief['title'], 'facts': brief['facts'], 'duration_seconds': duration,
        'min_words': min_words, 'max_words': max_words,
        'instructions': 'Produce exactly 5 short narration paragraphs in English separated by blank lines. Start with a hook, explain the supplied facts, end with a memorable conclusion. No extra factual claims, numbers or citations. Respect word bounds. Return narration only.'
    }
    payload = json.dumps({'model': model, 'stream': False, 'prompt': json.dumps(task, ensure_ascii=False), 'options': {'temperature': 0.2}}).encode('utf-8')
    req = urllib.request.Request(url.rstrip('/') + '/api/generate', data=payload, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=75) as res:
        return json.load(res)['response'].strip()


def make_draft(strategy, use_ollama=False, model='qwen3:8b', ollama_url='http://localhost:11434'):
    topic = strategy['topic']
    if topic not in BRIEFS:
        raise ValueError('Desteklenmeyen topic: ' + str(topic))
    brief = BRIEFS[topic]
    low, high = map(int, strategy['duration_band_seconds'].split('-'))
    duration = (low + high) // 2
    tolerance_seconds = 3
    min_seconds = max(low, duration - tolerance_seconds)
    max_seconds = min(high, duration + tolerance_seconds)
    min_words = int(min_seconds * WORD_RATE + 0.999)
    max_words = int(max_seconds * WORD_RATE)
    chunks = EXPANDED_SCENES[topic][:]
    mode = 'expanded_curated_template'
    if use_ollama:
        output = ollama_generate(brief, duration, model, ollama_url, min_words, max_words)
        suggested = [s.strip() for s in re.split(r'\n\s*\n', output) if s.strip()]
        if len(suggested) == 5 and min_words <= word_count(' '.join(suggested)) <= max_words:
            chunks = suggested
            mode = 'ollama_draft'
        else:
            mode = 'expanded_curated_template_ollama_fallback'
    narration = ' '.join(chunks)
    count = word_count(narration)
    if not (min_words <= count <= max_words):
        raise ValueError(f'Senaryo hedefe uymuyor: {count} kelime; gerekli {min_words}-{max_words}.')
    expected_duration = round(count / WORD_RATE, 1)
    scenes = []
    start = 0.0
    for i, content in enumerate(chunks):
        end = expected_duration if i == len(chunks) - 1 else round(start + expected_duration * word_count(content) / count, 2)
        scenes.append({'scene': i + 1, 'start_seconds': round(start, 2), 'end_seconds': round(end, 2),
                       'visual_prompt': 'Illustrate this idea without text overlays: ' + content,
                       'on_screen_text': content, 'status': 'visual_to_produce'})
        start = end
    return {
        'schema_version': '1.0', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'topic': topic, 'title': brief['title'], 'language': 'en',
        'target_duration_seconds': duration, 'target_duration_band': strategy['duration_band_seconds'],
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
        'warnings': [
            'Source URLs are candidates only, NOT checked or verified automatically.',
            'Narration, claims, visual assets and publication metadata require manual review.',
            'Duration estimated at 2.1 words per second; actual TTS duration must be measured before final rendering.',
            'Suggested publishing time is exploratory, not a validated prediction.'
        ]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic', choices=list(BRIEFS))
    parser.add_argument('--ollama', action='store_true')
    parser.add_argument('--model', default='qwen3:8b')
    parser.add_argument('--ollama-url', default='http://localhost:11434')
    args = parser.parse_args()
    if not STRATEGY.exists():
        raise SystemExit('Strateji raporu bulunamadi. Once python src/09_content_strategy_engine.py calistir.')
    strategy = json.loads(STRATEGY.read_text(encoding='utf-8'))
    if args.topic:
        strategy['topic'] = args.topic
        strategy['duration_band_seconds'] = '46-60'
        strategy['weekday_utc'] = None
        strategy['hour_utc'] = None
    if not strategy.get('topic') or not strategy.get('duration_band_seconds'):
        raise SystemExit('Strateji raporunda topic veya duration_band_seconds eksik.')
    draft = make_draft(strategy, args.ollama, args.model, args.ollama_url)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'video_script_draft.json'
    path.write_text(json.dumps(draft, indent=2, ensure_ascii=False), encoding='utf-8')
    (OUT / 'narration.txt').write_text(draft['narration'] + '\n', encoding='utf-8')
    print('Konu:', draft['topic'])
    print('Baslik:', draft['title'])
    print('Kelime:', draft['narration_word_count'])
    print('Tahmini okuma suresi (sn):', draft['estimated_narration_seconds_at_2_1_wps'])
    print('Kaynak dogrulamasi:', draft['fact_check_status'])
    print('Yayin durumu:', draft['publication_status'])
    print('Cikti:', path)


if __name__ == '__main__':
    main()
