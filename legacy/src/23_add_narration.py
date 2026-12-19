"""Add English narration and burned-in captions to an existing video."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--text', required=True, help='English narration')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.video.resolve()
    output = args.output.resolve()
    if not source.is_file() or output.exists() or output.suffix.lower() != '.mp4':
        parser.error('Girdi mevcut olmali ve cikti yeni bir MP4 dosyasi olmali.')
    spec = importlib.util.spec_from_file_location(
        'renderer', Path(__file__).with_name('11_video_renderer.py'))
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)

    sentences = re.split(r'(?<=[.!?])\s+', ' '.join(args.text.split()))
    if not sentences[0]:
        parser.error('Anlatim metni bos.')
    probe = json.loads(renderer.run([
        'ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type:format=duration',
        '-of', 'json', source,
    ]))
    duration = float(probe['format']['duration'])
    has_audio = any(stream['codec_type'] == 'audio' for stream in probe['streams'])
    with TemporaryDirectory(prefix='shorts_narration_') as directory:
        work = Path(directory)
        tracks = []
        for index, sentence in enumerate(sentences):
            wav = work / f'line{index}.wav'
            if os.name == 'nt':
                renderer.windows_speech(sentence, wav, 0)
            else:
                script = work / f'line{index}.txt'
                script.write_text(sentence, encoding='utf-8')
                renderer.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                              f'flite=textfile={script.name}:voice=slt', wav], cwd=work)
            tracks.append((sentence, wav, renderer.duration_of(wav)))

        spare = duration - sum(length for _, _, length in tracks)
        if spare < 0.1:
            parser.error('Anlatim videoya sigmadi. Metni kisaltip tekrar deneyin.')
        gap = min(1.0, spare / len(tracks))
        start = gap / 2
        inputs = ['-i', source]
        filters = []
        labels = []
        cues = []
        if has_audio:
            filters.append('[0:a:0]volume=-24dB[original]')
            labels.append('[original]')
        for index, (sentence, wav, length) in enumerate(tracks, 1):
            inputs.extend(['-i', wav])
            filters.append(f'[{index}:a]adelay={round(start * 1000)}:all=1[voice{index}]')
            labels.append(f'[voice{index}]')
            end = start + length
            cues.append(f'{index}\n{renderer.stamp(start)} --> {renderer.stamp(end)}\n{sentence}\n')
            start = end + gap
        (work / 'captions.srt').write_text('\n'.join(cues), encoding='utf-8')
        filters.append(''.join(labels) +
                       f'amix=inputs={len(labels)}:duration=longest:normalize=0,'
                       'alimiter=limit=0.95,apad[audio]')
        filters.append(
            "[0:v:0]scale=720:1280:force_original_aspect_ratio=decrease,"
            "pad=720:1280:(ow-iw)/2:(oh-ih)/2,setsar=1,"
            "subtitles=captions.srt:force_style='FontName=Arial,FontSize=16,"
            "Bold=1,Outline=2,Shadow=0,MarginV=70'[video]"
        )
        rendered = work / 'rendered.mp4'
        renderer.run([
            'ffmpeg', '-v', 'error', *inputs, '-filter_complex', ';'.join(filters),
            '-map', '[video]', '-map', '[audio]', '-t', f'{duration:.3f}',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
            '-movflags', '+faststart', rendered,
        ], cwd=work)
        output.parent.mkdir(parents=True, exist_ok=True)
        with rendered.open('rb') as result, output.open('xb') as target:
            shutil.copyfileobj(result, target)
    print(f'Final MP4: {output}')


if __name__ == '__main__':
    main()
