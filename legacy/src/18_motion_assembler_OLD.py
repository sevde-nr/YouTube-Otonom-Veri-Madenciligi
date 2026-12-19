"""Assemble pre-rendered genuine video clips; no Ken Burns / still-image substitution."""
from __future__ import annotations
import argparse, importlib.util, json, os, shutil, subprocess, tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DRAFT=ROOT/'outputs'/'content_generation'/'video_script_draft.json'
CLIPS=ROOT/'outputs'/'visual_assets'/'motion_clips'
DEST=ROOT/'outputs'/'video_render'/'shorts_draft.mp4'
REPORT=ROOT/'outputs'/'video_render'/'motion_render_report.json'


def video_helpers():
    spec=importlib.util.spec_from_file_location('existing_renderer',ROOT/'src'/'11_video_renderer.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def probe(path):
    result=subprocess.run(['ffprobe','-v','error','-show_entries','format=duration:stream=codec_type,width,height',
                          '-of','json',str(path)],capture_output=True,text=True,check=True)
    data=json.loads(result.stdout)
    videos=[s for s in data.get('streams',[]) if s.get('codec_type')=='video']
    audios=[s for s in data.get('streams',[]) if s.get('codec_type')=='audio']
    if not videos:raise ValueError('Video akisi yok: '+str(path))
    return float(data['format']['duration']),videos[0],bool(audios)




def create_compact_srt(path, narration, duration):
    words = narration.strip().split()
    if not words:
        raise ValueError("Altyazi icin anlatim metni bos.")

    chunks = []
    current = []
    for word in words:
        candidate = " ".join(current + [word])
        if current and (len(current) >= 6 or len(candidate) > 38):
            chunks.append(current)
            current = [word]
        else:
            current.append(word)
    if current:
        chunks.append(current)

    def two_lines(chunk):
        if len(" ".join(chunk)) <= 22 or len(chunk) == 1:
            return " ".join(chunk)
        best_split = min(
            range(1, len(chunk)),
            key=lambda i: (max(len(" ".join(chunk[:i])), len(" ".join(chunk[i:]))),
                           abs(len(" ".join(chunk[:i])) - len(" ".join(chunk[i:]))))
        )
        return " ".join(chunk[:best_split]) + "\n" + " ".join(chunk[best_split:])

    def stamp(sec):
        milliseconds = round(max(0.0, sec) * 1000)
        hours, remainder = divmod(milliseconds, 3600000)
        minutes, remainder = divmod(remainder, 60000)
        seconds, ms = divmod(remainder, 1000)
        return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"

    total_words = len(words)
    elapsed_words = 0
    lines = []
    for i, chunk in enumerate(chunks, 1):
        start = duration * elapsed_words / total_words
        elapsed_words += len(chunk)
        end = duration * elapsed_words / total_words
        lines.append(f"{i}\n{stamp(start)} --> {stamp(end)}\n{two_lines(chunk)}\n")
    path.write_text("\n".join(lines), encoding="utf-8")
    return len(chunks)

def assemble(preview_loop=False):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        raise RuntimeError('ffmpeg / ffprobe PATH icinde bulunamadi.')
    if os.name!='nt':
        raise RuntimeError('Mevcut seslendirme modulu Windows SAPI kullaniyor; Windows uzerinde calistirin.')
    draft=json.loads(DRAFT.read_text(encoding='utf-8-sig'))
    scenes=draft['scenes']
    videos=[CLIPS/f'scene_{i:02}.mp4' for i in range(1,len(scenes)+1)]
    absent=[str(p) for p in videos if not p.is_file()]
    if absent:raise RuntimeError('Eksik hareketli sahne MP4:\n'+'\n'.join(absent))
    helper=video_helpers()
    DEST.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='shorts_motion_') as tmpstr:
        tmp=Path(tmpstr)
        wav=tmp/'narration.wav'
        helper.windows_speech(draft['narration'],wav,0)
        duration=helper.duration_of(wav)
        weights=[max(1,len(s.get('on_screen_text','').split())) for s in scenes]
        total=sum(weights)
        scene_durations=[duration*x/total for x in weights]
        srt=DEST.parent/'scene_subtitles.srt'
        create_compact_srt(srt,draft['narration'],duration)
        shutil.copyfile(srt,tmp/'captions.srt')
        short=[]
        for i,(clip,needed) in enumerate(zip(videos,scene_durations),1):
            length, _,_=probe(clip)
            if length+0.20<needed:
                short.append((str(clip),round(length,2),round(needed,2)))
        if short and not preview_loop:
            raise RuntimeError('Klipler seslendirme icin cok kisa. Gercek hareketli video sunmak icin yeterli kare gerekli. '
                               'Yalnizca teknik onizleme icin --allow-loop-preview kullanabilirsiniz. Eksikler: '+repr(short))
        processed=[]
        for i,(clip,seconds) in enumerate(zip(videos,scene_durations),1):
            out=tmp/f'part_{i:02}.mp4'
            cmd=['ffmpeg','-y']
            if preview_loop:cmd+=['-stream_loop','-1']
            cmd+=['-i',str(clip),'-t',f'{seconds:.3f}',
                  '-vf','scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,fps=25,format=yuv420p',
                  '-an','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p',str(out)]
            helper.run(cmd)
            processed.append(out)
        concat=tmp/'inputs.txt'
        concat.write_text(''.join(f"file '{x.name}'\n" for x in processed),encoding='utf-8')
        helper.run(['ffmpeg','-y','-f','concat','-safe','0','-i','inputs.txt','-c','copy','joined.mp4'],cwd=tmp)
        caption_filter=("subtitles=captions.srt:force_style='FontName=Arial,FontSize=14,Bold=1,"
                        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,"
                        "Outline=2,Shadow=1,Alignment=2,MarginV=82'")
        helper.run(['ffmpeg','-y','-i','joined.mp4','-i','narration.wav','-vf',caption_filter,
                    '-map','0:v:0','-map','1:a:0','-c:v','libx264','-preset','fast','-crf','18',
                    '-c:a','aac','-b:a','160k','-t',f'{duration:.3f}','-movflags','+faststart',str(DEST)],cwd=tmp)
    final_duration,video,has_audio=probe(DEST)
    if not has_audio or video['width']!=720 or video['height']!=1280 or not (8<=final_duration<=180):
        raise RuntimeError('Final QA (ses, 9:16, 8-180 sn) basarisiz.')
    report={'video':str(DEST),'duration_seconds':round(final_duration,2),'audio_present':has_audio,
            'resolution':'720x1280','scene_count':len(videos),
            'visual_mode':'video_clips' if not short else 'repeated_short_clips_TECHNICAL_PREVIEW',
            'preview_loop':preview_loop,'short_source_clips':short,'human_visual_approval':'REQUIRED',
            'fact_check_status':draft.get('fact_check_status','NOT_VERIFIED')}
    REPORT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Sesli, altyazili final video:',DEST)
    print('Kalite kontrolu manuel yapilmadan YouTube yuklemesine izin verilmez.')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--allow-loop-preview',action='store_true',help='Kisa MP4 klipleri tekrarla. Yayin icin KULLANILMAMALI.')
    args=parser.parse_args()
    assemble(args.allow_loop_preview)
