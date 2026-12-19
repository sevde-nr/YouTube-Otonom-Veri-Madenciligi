from pathlib import Path
import argparse
import json
import re

ROOT = Path(__file__).resolve().parents[1]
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


def describe_scene(scene, topic, index):
    base = clean(scene.get('on_screen_text') or scene.get('visual_prompt'))
    if topic == 'Technology' and ('GPS' in base.upper() or 'SATELLITE' in base.upper() or index < 5):
        return GPS_SHOTS[index % len(GPS_SHOTS)]
    return f'A distinct literal scene visually explaining this narration without written words: {base}'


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
    for i, (source, w) in enumerate(zip(draft['scenes'], weight)):
        end = narration_seconds if i == len(weight) - 1 else round(start + narration_seconds * w / total, 2)
        shot = describe_scene(source, topic, i)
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = p.parse_args()
    if not args.input.is_file():
        raise SystemExit(f'Kaynak senaryo bulunamadi: {args.input}\nOnce python src/10_script_generation.py calistir.')
    plan = build_plan(json.loads(args.input.read_text(encoding='utf-8')))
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
        if warning.startswith('Target duration'):
            print('UYARI:', warning)

if __name__ == '__main__':
    main()
