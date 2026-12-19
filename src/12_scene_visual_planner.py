from pathlib import Path
import argparse
import copy
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from asset_fingerprint import script_hash  # noqa: E402

DEFAULT_TRACK = ROOT / 'outputs' / 'voice' / 'voice_track.json'
DEFAULT_INPUT = ROOT / 'outputs' / 'content_generation' / 'video_script_draft.json'
DEFAULT_OUTPUT = ROOT / 'outputs' / 'visual_planning' / 'scene_visual_plan.json'

TOPIC_STYLES = {
    'Technology': 'photorealistic cinematic 3D technology explainer, realistic materials and lighting',
    'Space': 'scientifically inspired space visualization, cinematic celestial imagery',
    'Science': 'clear cinematic scientific visualization, physically plausible objects',
    'Artificial Intelligence': 'clean modern AI technology visualization, concrete physical scenes',
    'Geography': 'accurate geographic visualization, detailed landscapes and globe',
    'General Knowledge': 'cinematic documentary educational visualization'
}

GPS_SHOTS = [
    'A smartphone displaying a navigation map in the foreground, Earth and GPS satellites visible behind it, believable scale',
    'Multiple GPS satellites orbiting Earth, wide cinematic view, distinct orbital paths',
    'Close-up of a GPS satellite transmitting a conceptual blue radio pulse toward a receiver on Earth',
    'A smartphone receiver in an urban street with translucent distance spheres from multiple GPS satellites, clear geometric composition',
    'A person using a navigation map on a phone on a real city sidewalk; subtle satellite signal visualization overhead'
]


def clean(s):
    return re.sub(r'\s+', ' ', str(s or '')).strip()


GPS_SHOT_KEYWORDS = [
    ('phone', 'where you', 'new place'),
    ('orbiting', 'satellites orbiting', 'broadcast'),
    ('timing', 'sends', 'signals were sent', 'traveled'),
    ('distance', 'speed', 'position', 'clock'),
    ('blue dot', 'map', 'navigate', 'overhead'),
]


def literal_description(base):
    return f'A distinct literal scene visually explaining this narration without written words: {base}'


def assign_descriptions(scenes, topic):
    """One description per scene; curated GPS shots are matched by content and used at most once."""
    texts = [clean(s.get('on_screen_text') or s.get('visual_prompt')) for s in scenes]
    result = [literal_description(text) for text in texts]
    if topic == 'Technology':
        used = set()
        for shot_index, keywords in enumerate(GPS_SHOT_KEYWORDS):
            scores = [(sum(k in text.lower() for k in keywords), -i, i) for i, text in enumerate(texts) if i not in used]
            best = max(scores, default=None)
            if best and best[0] > 0:
                used.add(best[2])
                result[best[2]] = GPS_SHOTS[shot_index]
    if len(set(result)) != len(result):
        raise ValueError('Sahne gorsel tanimlari tekrar ediyor; tekrar eden sahne plani uretilmedi.')
    return result


def build_plan(draft):
    if not isinstance(draft.get('scenes'), list) or not draft['scenes']:
        raise ValueError('Senaryo JSON icinde scenes listesi bulunamadi.')
    narration_seconds = float(draft.get('estimated_narration_seconds_at_2_1_wps') or 0)
    target_seconds = float(draft.get('target_duration_seconds') or 0)
    if narration_seconds <= 0:
        raise ValueError('Tahmini anlatim suresi gecersiz.')
    topic = clean(draft.get('topic'))
    style = TOPIC_STYLES.get(topic, 'cinematic educational explainer')
    scenes = []
    start = 0.0
    weight = [max(len(re.findall(r"\b[\w'-]+\b", clean(s.get('on_screen_text')))), 1) for s in draft['scenes']]
    total = sum(weight)
    descriptions = assign_descriptions(draft['scenes'], topic)
    for i, (source, w) in enumerate(zip(draft['scenes'], weight)):
        end = narration_seconds if i == len(weight) - 1 else round(start + narration_seconds * w / total, 2)
        shot = descriptions[i]
        scenes.append({
            'scene_id': i + 1,
            'start_seconds': round(start, 2),
            'end_seconds': round(end, 2),
            'duration_seconds': round(end - start, 2),
            'narration_segment': clean(source.get('on_screen_text')),
            'visual_description': shot,
            'image_prompt_en': f'{shot}. {style}. Portrait 9:16 composition, focal subject in center, strong visual depth, vivid but natural color grading, no typography, no captions, no watermarks, no logos.',
            'video_prompt_en': f'{shot}. Smooth subtle camera movement, natural cinematic motion, physically plausible movement, stable geometry, portrait 9:16, no text, no watermarks.',
            'negative_prompt_en': 'text, letters, captions, watermark, logo, distortion, warped geometry, duplicates, extra limbs, flicker, fast cuts',
            'preferred_asset_type': 'image_to_video',
            'fallback_asset_type': 'ai_image_with_slow_pan_zoom',
            'camera_motion': ['slow_push_in', 'gentle_orbit', 'slow_pan_right', 'slow_pull_back', 'slow_pan_left'][i % 5],
            'asset_status': 'NOT_GENERATED',
            'source_scene_id': source.get('scene', i + 1)
        })
        start = end
    warnings = [
        'This is a scene and prompt plan only; NO AI image/video has been generated.',
        'Fact-check status is inherited from the script; visual prompts are not evidence of factual correctness.',
        'Timing uses estimated narration duration. Re-align scenes to measured TTS audio before final rendering.',
        'Storyboard prompts must be reviewed for scientific accuracy and visual consistency.'
    ]
    if abs(narration_seconds - target_seconds) > 5:
        warnings.append(f'Target duration {target_seconds:g}s differs from estimated spoken duration {narration_seconds:g}s; expand or revise the script before final rendering.')
    return {
        'schema_version': '1.0', 'source_title': draft.get('title'), 'topic': topic,
        'canvas': {'width': 1080, 'height': 1920, 'aspect_ratio': '9:16'},
        'target_duration_seconds': target_seconds,
        'planned_visual_duration_seconds': narration_seconds,
        'fact_check_status': draft.get('fact_check_status', 'NOT_VERIFIED'),
        'publication_status': 'REQUIRES_HUMAN_APPROVAL',
        'number_of_scenes': len(scenes), 'scenes': scenes, 'warnings': warnings
    }


# ------------------------------------------------------------------ audio-first timed plan
# Generic, category-independent prompt builder: shot scale controls subject size, the lower third is
# kept clean for captions, consecutive scenes never share a shot scale, and motion prompts describe
# real movement (no static-image zoom, no ping-pong).
SHOTS = {
    'extreme_close': ('Extreme close-up of', 'the subject fills most of the frame'),
    'close': ('Close-up of', 'the subject fills about two thirds of the frame'),
    'medium': ('Medium shot of', 'the subject occupies about half of the frame'),
    'wide': ('Wide cinematic shot of', 'the main subject is large and clearly readable, at least a third of the frame'),
    'aerial': ('High aerial view of', 'the main subject is clearly readable in the upper part of the frame'),
    'macro': ('Macro shot of', 'fine detail of the subject fills the frame'),
}
SHOT_ROTATION = ['close', 'wide', 'medium', 'extreme_close', 'aerial', 'macro']
CONTINUATION = {'extreme_close': 'medium', 'close': 'wide', 'medium': 'close', 'wide': 'close',
                'aerial': 'medium', 'macro': 'close'}
NEGATIVE = ('text, letters, numbers, captions, labels, watermark, logo, distorted shapes, warped geometry, '
            'duplicated objects, extra limbs, flicker, sudden cuts, static frame, large empty black areas')
SAFE_AREA = ('main subject placed in the upper two thirds of a vertical 9:16 frame, '
             'lower third darker and uncluttered for captions')
NO_TEXT = 'No text, no letters, no numbers, no labels, no logos, no watermark.'


# Small / tiny subjects (insects, droplets, cells...) are rendered tiny by wide shots and vanish in dark settings;
# the image pre-check (subject area >= 0.03) then rejects them (2026-12-17 Fireflies s5/s7). Framing and lighting
# are adapted at planning time; QA thresholds are unchanged.
SMALL_SUBJECT = re.compile(r'\b(firefl\w*|insects?|bees?|butterfl\w*|ladybugs?|spiders?|mosquito\w*|beetles?|ants|'
                           r'snowflakes?|droplets?|raindrops?|bacteri\w*|virus\w*|pollen|grains? of sand)\b', re.I)
SWARM = re.compile(r'\b(hundreds|thousands|swarms?|many|flocks?|crowds? of|scattered|in rhythm)\b', re.I)
DARK_SETTING = [(re.compile(r'\b(at|in the) night\b', re.I), 'at dusk'), (re.compile(r'\bnight\b', re.I), 'dusk'),
                (re.compile(r'\bfaint moonlight\b', re.I), 'soft blue dusk light'),
                (re.compile(r'\bdark\b', re.I), 'dim')]


def adapt_small_subject(spec, previous_shot=None):
    """Returns (spec, note|None). Single small subject -> macro / extreme close-up; a swarm -> one sharp individual
    in the foreground with the others as soft bokeh; dark settings -> dusk + fill light on the subject."""
    subject = spec.get('subject', '')
    if not SMALL_SUBJECT.search(subject):
        return spec, None
    out = copy.deepcopy(spec)
    notes = []
    if SWARM.search(subject):
        out['subject'] = subject + ', with one of them in sharp focus very close to the camera, large in the frame, ' \
                                   'the others glowing as soft out-of-focus bokeh behind it'
        notes.append('swarm->hero')
    if out.get('shot') not in ('macro', 'extreme_close'):
        out['shot'] = 'macro' if previous_shot != 'macro' else 'extreme_close'
        notes.append(f"shot {spec.get('shot')}->{out['shot']}")
    elif out['shot'] == previous_shot:
        out['shot'] = 'extreme_close' if out['shot'] == 'macro' else 'macro'
    text = ' '.join(str(out.get(k, '')) for k in ('subject', 'setting', 'lighting'))
    if any(p.search(text) for p, _ in DARK_SETTING):
        for key in ('subject', 'setting', 'lighting'):
            for pattern, repl in DARK_SETTING:
                out[key] = pattern.sub(repl, str(out.get(key, '')))
        out['lighting'] = out.get('lighting', '') + ", the subject's body clearly lit by soft warm fill light"
        notes.append('dark->dusk+fill')
    return out, ', '.join(notes) or None


def generic_spec(segment, index):
    return {'shot': SHOT_ROTATION[index % len(SHOT_ROTATION)],
            'subject': 'a concrete, literal real-world scene that shows: ' + clean(segment),
            'setting': 'a relevant, detailed environment', 'lighting': 'natural cinematic light',
            'motion': 'subtle natural movement of the main subject with a slow smooth camera move'}


def procedural_variant(spec, part):
    """A continuation piece of a procedural beat continues the motion instead of repeating it."""
    out = copy.deepcopy(spec)
    params = out.setdefault('params', {})
    if 'angle_start' in params or 'angle_end' in params or out.get('template') in ('orbit_top', 'phase_view'):
        defaults = {'orbit_top': (20, 110), 'phase_view': (215, 505)}.get(out.get('template'), (0, 90))
        a0, a1 = params.get('angle_start', defaults[0]), params.get('angle_end', defaults[1])
        params['angle_start'], params['angle_end'] = a1 + (a1 - a0) * (part - 1), a1 + (a1 - a0) * part
    if 'roll_degrees' in params:
        params['roll_degrees'] = -params['roll_degrees']
    params['variant'] = part
    return out


def cap(text):
    text = clean(text)
    return text[:1].upper() + text[1:]


def build_prompts(spec, topic):
    phrase, fill = SHOTS.get(spec.get('shot'), SHOTS['medium'])
    fill = cap(fill)
    style = TOPIC_STYLES.get(topic, 'cinematic educational explainer')
    image = (f"{phrase} {spec['subject']}, {spec['setting']}. {fill}; {SAFE_AREA}. "
             f"{cap(spec['lighting'])}, cinematic lighting with depth and atmosphere, rich realistic detail, {style}. "
             f"Background filled with relevant detail, no large empty areas. {NO_TEXT}")
    video = (f"{cap(spec['motion'])}. {phrase} {spec['subject']}, {spec['setting']}. "
             'Smooth continuous natural motion, stable shapes and geometry, consistent lighting, '
             f'cinematic, vertical 9:16. {NO_TEXT}')
    return image, video


def split_segment(word_times, a, b, max_len, words):
    """Split word range [a, b) into parts whose spoken span fits max_len (prefer punctuation)."""
    def span(x, y):
        return word_times[y][0] - word_times[x][0] if y < len(word_times) else word_times[y - 1][1] - word_times[x][0]
    if b - a <= 1 or span(a, b) <= max_len:
        return [(a, b)]
    mid = (word_times[a][0] + (word_times[b - 1][1])) / 2
    candidates = []
    for k in range(a + 1, b):
        punct = words[k - 1].endswith((',', ';', ':', '.', '?', '!'))
        candidates.append((0 if punct else 1, abs(word_times[k][0] - mid), k))
    fitting = [c for c in candidates if span(a, c[2]) <= max_len and span(c[2], b) <= max_len]
    k = min(fitting or candidates)[2]
    return split_segment(word_times, a, k, max_len, words) + split_segment(word_times, k, b, max_len, words)


def build_timed_plan(draft, track, clip_seconds, profile):
    """Scenes from MEASURED speech: beat boundaries come from aligned word times; long beats are split."""
    words, times = track['words'], [tuple(t) for t in track['word_times']]
    duration = float(track['duration_seconds'])
    if words != draft['narration'].split():
        raise ValueError('Ses izi kelimeleri taslak anlatimiyla uyusmuyor.')
    max_len = float(clip_seconds) - float(profile.get('scene_clip_margin_seconds', 0.15))
    min_len = float(profile.get('min_scene_seconds', 1.2))
    topic = clean(draft.get('topic'))
    pieces, index = [], 0
    for beat in draft['beats']:
        n = len(beat['text'].split())
        parts = split_segment(times, index, index + n, max_len, words)
        for j, (a, b) in enumerate(parts):
            pieces.append({'beat': beat, 'a': a, 'b': b, 'continuation': j > 0, 'part': j})
        index += n
    if index != len(words):
        raise ValueError('Beat kelime sayilari anlatimla uyusmuyor.')
    starts = [0.0] + [times[p['a']][0] for p in pieces[1:]]
    ends = starts[1:] + [duration]
    for p, st, en in zip(pieces, starts, ends):
        p['start'], p['end'] = st, en
    merged = []
    for p in pieces:  # merge a too-short piece into the previous one when the result still fits one clip
        if merged and p['end'] - p['start'] < min_len and p['end'] - merged[-1]['start'] <= max_len:
            merged[-1]['b'], merged[-1]['end'] = p['b'], p['end']
        else:
            merged.append(dict(p))
    warnings, scenes, previous_shot = [], [], None
    for i, p in enumerate(merged):
        spec = copy.deepcopy(p['beat'].get('visual') or generic_spec(' '.join(words[p['a']:p['b']]), i))
        engine, procedural = spec.pop('engine', None), spec.pop('procedural', None)
        fallback_procedural = spec.pop('fallback_procedural', None)  # only if the image route fails QA
        if engine and procedural and p['continuation']:
            procedural = procedural_variant(procedural, p['part'])
        if p['continuation']:
            spec['shot'] = CONTINUATION.get(spec.get('shot'), 'medium')
            spec['motion'] = 'the camera continues to move slowly; ' + spec['motion']
        if spec.get('shot') == previous_shot:
            spec['shot'] = next(s for s in SHOT_ROTATION if s != previous_shot)
        if not procedural:  # image route only (procedural scenes draw their own subject)
            spec, note = adapt_small_subject(spec, previous_shot)
            if note:
                warnings.append(f'Sahne {i + 1}: kucuk nesne uyarlamasi ({note}).')
        previous_shot = spec['shot']
        image, video = build_prompts(spec, topic)
        length = p['end'] - p['start']
        if length > max_len + 1e-6:
            warnings.append(f'Sahne {i + 1}: {length:.2f} sn > klip sinirina ({max_len:.2f}) sigmiyor.')
        if length < min_len:
            warnings.append(f'Sahne {i + 1}: {length:.2f} sn cok kisa.')
        scene = {
            'scene_id': i + 1, 'start_seconds': round(p['start'], 3), 'end_seconds': round(p['end'], 3),
            'duration_seconds': round(length, 3), 'narration_segment': ' '.join(words[p['a']:p['b']]),
            'word_range': [p['a'], p['b']], 'beat_index': p['beat']['beat_index'], 'continuation': p['continuation'],
            'shot': spec['shot'], 'visual_spec': spec, 'visual_description': spec['subject'],
            'image_prompt_en': image, 'video_prompt_en': video, 'negative_prompt_en': NEGATIVE,
            'preferred_asset_type': 'image_to_video', 'fallback_asset_type': None,
            'asset_status': 'NOT_GENERATED', 'timing_source': 'measured_tts_whisper'}
        if engine:  # per-scene engine choice (geometry/orbit/eclipse/phase -> procedural); default engine otherwise
            scene['engine'] = engine
        if procedural:
            scene['procedural'] = procedural
            scene['preferred_asset_type'] = 'procedural_animation'
        if fallback_procedural and not procedural:
            scene['fallback_procedural'] = fallback_procedural
            scene['fallback_asset_type'] = 'procedural_animation'
        scenes.append(scene)
    if len({s['image_prompt_en'] for s in scenes}) != len(scenes):
        raise ValueError('Sahne gorsel promptlari tekrar ediyor.')
    low, high = profile.get('approx_scenes', [0, 10 ** 6])
    if not low <= len(scenes) <= high:
        warnings.append(f'Sahne sayisi {len(scenes)} yaklasik aralik {low}-{high} disinda (kesin sinir degil).')
    return {
        'schema_version': '2.0', 'audio_first': True, 'source_title': draft.get('title'), 'topic': topic,
        'script_sha256': script_hash(draft), 'voice_fingerprint': track['fingerprint'],
        'canvas': {'width': 1080, 'height': 1920, 'aspect_ratio': '9:16'},
        'target_duration_seconds': duration, 'planned_visual_duration_seconds': duration,
        'clip_seconds': clip_seconds, 'max_scene_seconds': round(max_len, 3),
        'fact_check_status': draft.get('fact_check_status', 'NOT_VERIFIED'),
        'publication_status': 'REQUIRES_HUMAN_APPROVAL', 'number_of_scenes': len(scenes), 'scenes': scenes,
        'warnings': warnings + ['Prompts are generated from curated visual specs; scientific accuracy of visuals needs human review.']}


def draft_scenes_from_plan(plan):
    return [{'scene': s['scene_id'], 'start_seconds': s['start_seconds'], 'end_seconds': s['end_seconds'],
             'on_screen_text': s['narration_segment'], 'timing_source': s['timing_source'],
             'status': 'visual_to_produce'} for s in plan['scenes']]


def default_clip_seconds():
    cfg = json.loads((ROOT / 'config' / 'video_engines.json').read_text(encoding='utf-8'))
    params = cfg['engines'][cfg['default_engine']]['params']
    return params['frames'] / params['fps']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--voice-track', type=Path, default=DEFAULT_TRACK)
    args = p.parse_args()
    if not args.input.is_file():
        raise SystemExit(f'Kaynak senaryo bulunamadi: {args.input}\nOnce python src/10_script_generation.py calistir.')
    draft = json.loads(args.input.read_text(encoding='utf-8'))
    if draft.get('audio_first'):
        if not args.voice_track.is_file():
            raise SystemExit('Ses oncelikli taslak: once olculmus ses izi gerekli (auto_shorts.py prepare).')
        track = json.loads(args.voice_track.read_text(encoding='utf-8'))
        if track.get('fingerprint', {}).get('script_sha256') != script_hash(draft):
            raise SystemExit('Ses izi bu taslaga ait degil; prepare yeniden calistirilmali.')
        plan = build_timed_plan(draft, track, default_clip_seconds(), draft['production_constraint'])
        draft['scenes'] = draft_scenes_from_plan(plan)
        args.input.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding='utf-8')
    else:
        plan = build_plan(draft)
        plan['script_sha256'] = script_hash(draft)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Konu:', plan['topic'])
    print('Sahne:', plan['number_of_scenes'])
    print('Planlanan gorsel suresi:', plan['planned_visual_duration_seconds'], 'sn')
    print('Hedef sure:', plan['target_duration_seconds'], 'sn')
    print('Gorsel uretim:', 'HENUZ YAPILMADI')
    print('Kaynak dogrulama:', plan['fact_check_status'])
    print('Dosya:', args.output)
    for warning in plan['warnings']:
        if warning.startswith('Target duration') or plan.get('audio_first'):
            print('UYARI:', warning)

if __name__ == '__main__':
    main()
