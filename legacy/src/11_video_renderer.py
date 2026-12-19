from __future__ import annotations
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRIPT = ROOT / 'outputs' / 'content_generation' / 'video_script_draft.json'
DEFAULT_IMAGES = ROOT / 'outputs' / 'visual_assets' / 'images'
DEFAULT_OUTPUT = ROOT / 'outputs' / 'video_render'


def run(cmd, cwd=None):
    p = subprocess.run([str(x) for x in cmd], cwd=cwd, capture_output=True, text=True,
                       encoding='utf-8', errors='replace')
    if p.returncode:
        raise RuntimeError(f"Komut basarisiz ({p.returncode}):\n{p.stderr[-2500:]}")
    return p.stdout.strip()


def duration_of(path):
    return float(run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                      '-of', 'default=noprint_wrappers=1:nokey=1', str(path)]))


def windows_speech(text, target, rate):
    import base64
    script = r'''Add-Type -AssemblyName System.Speech
$text=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($env:SHORTS_TEXT_B64))
$voice=New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices=@($voice.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'en-*' })
if($voices.Count -eq 0){ throw 'No English Windows SAPI voice installed.' }
$voice.SelectVoice($voices[0].VoiceInfo.Name)
$voice.Rate=[int]$env:SHORTS_RATE
$voice.SetOutputToWaveFile($env:SHORTS_WAV_PATH)
$voice.Speak($text)
$voice.Dispose()
'''
    env = os.environ.copy()
    env['SHORTS_TEXT_B64'] = base64.b64encode(text.encode('utf-8')).decode('ascii')
    env['SHORTS_WAV_PATH'] = str(target.resolve())
    env['SHORTS_RATE'] = str(rate)
    p = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', script],
                       env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if p.returncode or not target.is_file():
        raise RuntimeError('Windows Ingilizce seslendirme hatasi: ' + (p.stderr or p.stdout)[-1600:])


def stamp(t):
    ms = max(0, round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'


def caption_chunks(narration, words_per_chunk=7):
    words = narration.strip().split()
    return [' '.join(words[i:i+words_per_chunk]) for i in range(0, len(words), words_per_chunk)]


def create_srt(path, narration, duration):
    chunks = caption_chunks(narration)
    if not chunks:
        raise ValueError('Narration bos.')
    weights = [len(x.split()) for x in chunks]
    total = sum(weights)
    start = 0.0
    lines = []
    for i, (chunk, weight) in enumerate(zip(chunks, weights), 1):
        end = duration if i == len(chunks) else start + duration * weight / total
        lines.append(f'{i}\n{stamp(start)} --> {stamp(end)}\n{chunk}\n')
        start = end
    path.write_text('\n'.join(lines), encoding='utf-8')
    return len(chunks)


def main():
    ap = argparse.ArgumentParser(description='Animated Ken Burns AI scenes with burned-in captions')
    ap.add_argument('--input', type=Path, default=DEFAULT_SCRIPT)
    ap.add_argument('--assets-dir', type=Path, default=DEFAULT_IMAGES)
    ap.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument('--rate', type=int, default=0, choices=range(-5, 6))
    ap.add_argument('--width', type=int, default=720)
    ap.add_argument('--height', type=int, default=1280)
    ap.add_argument('--fps', type=int, default=25)
    ap.add_argument('--silent-preview', action='store_true')
    args = ap.parse_args()
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        raise SystemExit('ffmpeg ve ffprobe PATH icinde olmali.')
    if args.width % 2 or args.height % 2 or args.fps <= 0:
        raise SystemExit('Goruntu boyutlari cift, FPS pozitif olmali.')
    data = json.loads(args.input.read_text(encoding='utf-8-sig'))
    text = data.get('narration', '').strip()
    scenes = data.get('scenes', [])
    if not text or not scenes:
        raise SystemExit('JSON icinde narration ve scenes zorunlu.')
    images = [args.assets_dir / f'scene_{i:02d}.png' for i in range(1, len(scenes)+1)]
    missing = [str(p) for p in images if not p.is_file()]
    if missing:
        raise SystemExit('Eksik AI gorselleri:\n' + '\n'.join(missing))
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='ai_shorts_') as td:
        tmp = Path(td)
        wav = tmp / 'narration.wav'
        if args.silent_preview:
            planned = float(data.get('estimated_narration_seconds_at_2_1_wps') or 53)
            run(['ffmpeg', '-y', '-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=mono',
                 '-t', str(planned), '-c:a', 'pcm_s16le', wav])
        else:
            if os.name != 'nt':
                raise SystemExit('Sesli mod Windows SAPI gerektiriyor.')
            print('Ingilizce seslendirme hazirlaniyor...', flush=True)
            windows_speech(text, wav, args.rate)
        duration = duration_of(wav)
        srt = args.output / 'scene_subtitles.srt'
        ncap = create_srt(srt, text, duration)
        # The subtitle file is referenced by relative filename in temp cwd to avoid escaping Windows drive colon.
        shutil.copyfile(srt, tmp / 'captions.srt')
        durations = [duration / len(scenes)] * len(scenes)
        clips = []
        for i, (img, segment_sec) in enumerate(zip(images, durations), 1):
            frames = max(1, round(segment_sec * args.fps))
            clip = tmp / f'clip_{i:02d}.mp4'
            # Subtle, continuous pan and slow zoom; direction varies between scenes.
            pan = '(iw-iw/zoom)/2' if i % 2 else '(iw-iw/zoom)*(on/' + str(max(frames,1)) + ')'
            vf = (f'scale={args.width*2}:{args.height*2}:force_original_aspect_ratio=increase,'
                  f'crop={args.width*2}:{args.height*2},'
                  f"zoompan=z='min(zoom+0.00055,1.12)':x='{pan}':"
                  f"y='(ih-ih/zoom)/2':d={frames}:s={args.width}x{args.height}:fps={args.fps},"
                  f'format=yuv420p')
            print(f'Hareketli sahne {i}/{len(images)} isleniyor...', flush=True)
            run(['ffmpeg','-y','-loop','1','-framerate',str(args.fps),'-i',img,
                 '-vf',vf,'-frames:v',str(frames),'-an','-c:v','libx264','-preset','veryfast',
                 '-crf','23','-pix_fmt','yuv420p',clip])
            clips.append(clip)
        concat = tmp / 'concat.txt'
        concat.write_text(''.join(f"file '{p.name}'\n" for p in clips), encoding='utf-8')
        joined = tmp / 'joined.mp4'
        run(['ffmpeg','-y','-f','concat','-safe','0','-i','concat.txt','-c','copy','joined.mp4'],cwd=tmp)
        final = args.output / 'shorts_draft.mp4'
        # Force burned English subtitles. This FFmpeg build must include libass/subtitles filter.
        subtitle_filter = ("subtitles=captions.srt:force_style='FontName=Arial,"
                           "FontSize=22,Bold=1,PrimaryColour=&H00FFFFFF,"
                           "OutlineColour=&H00000000,BorderStyle=1,Outline=3,"
                           "Shadow=1,Alignment=2,MarginV=175'")
        print('Altyazilar MP4 icine isleniyor...', flush=True)
        run(['ffmpeg','-y','-i','joined.mp4','-i','narration.wav',
             '-vf',subtitle_filter,'-map','0:v:0','-map','1:a:0','-c:v','libx264',
             '-preset','veryfast','-crf','22','-c:a','aac','-b:a','128k',
             '-t',str(duration),'-movflags','+faststart',str(final)],cwd=tmp)
        report = {
            'video':str(final),'subtitles':str(srt),'duration_seconds':duration,
            'scene_count':len(scenes),'caption_count':ncap,
            'visual_mode':'animated_pan_zoom_on_still_AI_images (NOT AI video generation)',
            'caption_timing':'estimated by word count; not forced aligned',
            'fact_check_status':data.get('fact_check_status','NOT_VERIFIED'),
            'publication_status':'REQUIRES_HUMAN_APPROVAL'
        }
        (args.output/'render_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        print('\nVIDEO HAZIR:',final)
        print('Sure:',round(duration,1),'sn | Sahneler:',len(scenes),'| Altyazi parcalari:',ncap)
        print('NOT: Bu gercek hareketli AI video degil; AI gorsellerine kamera hareketi uygulanir.')
        print('NOT: Altyazi zamanlari yaklasiktir; yayin oncesi kontrol edin.')

if __name__ == '__main__':
    main()
