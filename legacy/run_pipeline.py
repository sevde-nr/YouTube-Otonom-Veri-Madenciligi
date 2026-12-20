"""Kademeli proje baslaticisi. Yukleme islemini asla otomatik calistirmaz."""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'src'
DATA=ROOT/'data/processed/youtube_dataset_model_ready.csv'
GROWTH=ROOT/'data/processed/youtube_dataset_model_ready_growth.csv'
DRAFT=ROOT/'outputs/content_generation/video_script_draft.json'
PLAN=ROOT/'outputs/visual_planning/scene_visual_plan.json'
IMAGES=ROOT/'outputs/visual_assets/images'
VIDEO=ROOT/'outputs/video_render/shorts_draft.mp4'
def images_status():
    try:
        d=json.loads(DRAFT.read_text(encoding='utf-8-sig'))
        n=len(d.get('scenes',[]))
    except (ValueError,OSError):n=5
    return [IMAGES/f'scene_{i:02}.png' for i in range(1,n+1)]
def status():
    checks={'model_ready_data':DATA.is_file(),'growth_data_4247x56':GROWTH.is_file(),'ffmpeg':bool(shutil.which('ffmpeg')),'ffprobe':bool(shutil.which('ffprobe')),'script_json':DRAFT.is_file(),'scene_plan':PLAN.is_file(),'all_scene_images':all(p.is_file() for p in images_status()),'mp4':VIDEO.is_file()}
    for k,v in checks.items():print(f'{"OK " if v else "YOK"}  {k}')
    if DRAFT.is_file():
        try: print('Sahne sayisi:',len(json.loads(DRAFT.read_text(encoding='utf-8-sig')).get('scenes',[])))
        except ValueError: print('UYARI: Script JSON gecersiz!')
    return checks
def run(script,*args):
    cmd=[sys.executable,str(SRC/script),*args];print('CALISIYOR:', ' '.join(cmd),flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
def main():
    parser=argparse.ArgumentParser(description='YouTube veri+icerik uretim adimlari')
    parser.add_argument('step',choices=['status','strategy','script','plan','render','preview','prepare','growth_model','growth_eda','literature_test','youtube_auth','youtube_snapshot','youtube_preview','youtube_upload'])
    parser.add_argument('--confirm-upload', action='store_true', help='Yalnizca private gercek yuklemeyi onayla')
    parser.add_argument('--topic',help='Orn: Technology, Science')
    args=parser.parse_args()
    if args.step=='status':status();return
    if args.step=='youtube_auth':run('15_youtube_channel.py','auth');return
    if args.step=='youtube_snapshot':run('15_youtube_channel.py','snapshot');return
    if args.step=='youtube_preview':run('14_youtube_uploader.py');return
    if args.step=='youtube_upload':
        if not args.confirm_upload:raise SystemExit('Gercek yukleme icin --confirm-upload parametresi gerekli. Video yalnizca private yuklenir.')
        subprocess.run([sys.executable, str(ROOT/'auto_shorts.py'), 'upload-private',
                        '--confirm-upload'], cwd=ROOT, check=True);return
    if args.step=='literature_test':
        if not GROWTH.is_file():raise SystemExit('Growth CSV eksik: '+str(GROWTH))
        run('08_literature_ablation.py');return
    if args.step=='growth_model':
        if not GROWTH.is_file():raise SystemExit('Growth CSV eksik: '+str(GROWTH))
        run('07_growth_modeling.py');return
    if args.step=='growth_eda':
        if not GROWTH.is_file():raise SystemExit('Growth CSV eksik: '+str(GROWTH))
        run('06_growth_eda.py');return
    if args.step in ('strategy','prepare'):
        if not DATA.is_file():raise SystemExit('Eksik veri: '+str(DATA))
        run('09_content_strategy_engine.py',*(['--topic',args.topic] if args.topic else []))
    if args.step in ('script','prepare'):
        if not (ROOT/'outputs/strategy/strategy_report.json').exists():raise SystemExit('Strateji eksik. Once strategy calistir.')
        run('10_script_generation.py',*(['--topic',args.topic] if args.topic else []))
    if args.step in ('plan','prepare'):
        if not DRAFT.exists():raise SystemExit('Senaryo eksik. Once script calistir.')
        run('12_scene_visual_planner.py')
    if args.step in ('render','preview'):
        checks=status()
        if not checks['all_scene_images']:raise SystemExit('Eksik AI sahne gorselleri: '+', '.join(str(p) for p in images_status() if not p.is_file()))
        if not checks['ffmpeg'] or not checks['ffprobe']:raise SystemExit('ffmpeg ve ffprobe PATH icinde olmali')
        run('11_video_renderer.py',*(['--silent-preview'] if args.step=='preview' else []))
if __name__=='__main__':main()
