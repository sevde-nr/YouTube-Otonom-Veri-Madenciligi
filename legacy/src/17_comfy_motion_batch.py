"""Run a VALIDATED ComfyUI image-to-video API workflow for each existing scene image.

This does not repair a broken SparseCtrl workflow and will never relabel a bad video as good.
Requires a genuine API-format export (node-id -> class_type/inputs) and local ComfyUI.
"""
from __future__ import annotations
import argparse
import copy
import json
import os
import time
import uuid
from pathlib import Path
from urllib.parse import urlencode
import requests

ROOT=Path(__file__).resolve().parents[1]
IMAGES=ROOT/'outputs'/'visual_assets'/'images'
CLIPS=ROOT/'outputs'/'visual_assets'/'motion_clips'
PLAN=ROOT/'outputs'/'visual_planning'/'scene_visual_plan.json'


def api_workflow(path):
    raw=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if 'nodes' in raw or not isinstance(raw,dict):
        raise ValueError('Bu ComfyUI editor JSON dosyasi. API formatinda disari aktarilmis JSON gerekli.')
    if not all(isinstance(v,dict) and 'class_type' in v and 'inputs' in v for v in raw.values()):
        raise ValueError('ComfyUI API format hatali: node id -> class_type + inputs bekleniyor.')
    classes={v['class_type'] for v in raw.values()}
    if 'LoadImage' not in classes:
        raise ValueError('Workflow icinde LoadImage node bulunmuyor.')
    if 'VHS_VideoCombine' not in classes:
        raise ValueError('Workflow icinde VHS_VideoCombine node bulunmuyor.')
    if not any('AnimateDiff' in c or c.startswith('ADE_') for c in classes):
        raise ValueError('Workflow AnimateDiff motion node icermiyor. Videoyu hareketlendiren model eksik.')
    return raw


def one_node(wf, typ):
    nodes=[k for k,v in wf.items() if v.get('class_type')==typ]
    if len(nodes)!=1:
        raise ValueError(f'{typ} icin tam 1 node gerekiyor, bulunan: {nodes}. Workflow sadeleştirilmeli.')
    return nodes[0]


def ready_workflow(template, uploaded_filename, prompt, negative):
    wf=copy.deepcopy(template)
    wf[one_node(wf,'LoadImage')]['inputs']['image']=uploaded_filename
    ids=[k for k,n in wf.items() if n['class_type']=='CLIPTextEncode']
    if len(ids)!=2:
        raise ValueError(f'Pozitif/negatif icin tam iki CLIPTextEncode bekleniyor, bulunan={ids}')
    # Set placeholders, avoid guessing positive vs negative from arbitrary node numbering.
    # User must put the exact markers below into their exported workflow text widgets.
    hits_pos=hits_neg=0
    for k in ids:
        t=str(wf[k]['inputs'].get('text',''))
        if '{{MOTION_PROMPT}}' in t:
            wf[k]['inputs']['text']=t.replace('{{MOTION_PROMPT}}',prompt);hits_pos+=1
        if '{{NEGATIVE_PROMPT}}' in t:
            wf[k]['inputs']['text']=t.replace('{{NEGATIVE_PROMPT}}',negative);hits_neg+=1
    if hits_pos!=1 or hits_neg!=1:
        raise ValueError('API workflow pozitif prompt metninde {{MOTION_PROMPT}}, negatifte {{NEGATIVE_PROMPT}} yer almali.')
    for k,n in wf.items():
        if n['class_type']=='VHS_VideoCombine':
            n['inputs']['filename_prefix']='AutoShorts_AI_motion'
            n['inputs']['save_output']=True
    return wf


def put_image(server,path):
    with path.open('rb') as f:
        r=requests.post(server+'/upload/image',files={'image':(path.name,f,'image/png')},
                        data={'overwrite':'true'},timeout=120)
    r.raise_for_status()
    return r.json()['name']


def run_one(server,template,image_file,positive,negative,output,timeout=900):
    uploaded=put_image(server,image_file)
    wf=ready_workflow(template,uploaded,positive,negative)
    r=requests.post(server+'/prompt',json={'prompt':wf,'client_id':str(uuid.uuid4())},timeout=60)
    r.raise_for_status()
    result=r.json()
    if result.get('node_errors'):
        raise RuntimeError('ComfyUI graph validation error: '+repr(result['node_errors']))
    prompt_id=result['prompt_id']
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        hr=requests.get(server+'/history/'+prompt_id,timeout=30);hr.raise_for_status()
        rec=hr.json().get(prompt_id)
        if rec:
            status=rec.get('status',{})
            if status.get('status_str')=='error':
                raise RuntimeError('ComfyUI execution error: '+repr(status.get('messages',[]))[:1200])
            videos=[]
            for nd in rec.get('outputs',{}).values():
                for kind in ('gifs','videos','files'):
                    for item in nd.get(kind,[]):
                        name=item.get('filename','')
                        if name.lower().endswith(('.mp4','.webm','.mov','.gif')):
                            videos.append(item)
            if not videos:
                raise RuntimeError('ComfyUI bitti ancak VHS Video Combine MP4 kaydi history icinde bulunamadi.')
            vid=videos[-1]
            qr={'filename':vid['filename'],'subfolder':vid.get('subfolder',''),'type':vid.get('type','output')}
            video_bytes=requests.get(server+'/view',params=qr,timeout=300)
            video_bytes.raise_for_status()
            if not vid['filename'].lower().endswith('.mp4'):
                raise RuntimeError('Beklenen MP4 yerine '+vid['filename']+' alindi. Workflow Video Combine formatini mp4 yap.')
            output.parent.mkdir(parents=True,exist_ok=True)
            output.write_bytes(video_bytes.content)
            if output.stat().st_size<8000:
                output.unlink(missing_ok=True)
                raise RuntimeError('ComfyUI MP4 cikti dosyasi beklenenden kucuk veya bos.')
            return {'prompt_id':prompt_id,'bytes':output.stat().st_size}
        time.sleep(3)
    raise TimeoutError('ComfyUI video uretimi zaman asimi: '+prompt_id)


def main():
    ap=argparse.ArgumentParser(description='Existing AI scene PNG -> AnimateDiff video via ComfyUI API workflow')
    ap.add_argument('--workflow',required=True,type=Path,help='Dogru calistigi test edilmis API formatinda motion workflow JSON')
    ap.add_argument('--server',default='http://127.0.0.1:8188')
    ap.add_argument('--timeout',type=int,default=900)
    args=ap.parse_args()
    template=api_workflow(args.workflow)
    plan=json.loads(PLAN.read_text(encoding='utf8'))
    scenes=plan.get('scenes',[])
    if not scenes: raise SystemExit('Sahne plani bos.')
    server=args.server.rstrip('/')
    requests.get(server+'/system_stats',timeout=10).raise_for_status()
    for i,scene in enumerate(scenes,1):
        inp=IMAGES/f'scene_{i:02}.png'
        if not inp.exists():raise SystemExit('Eksik ComfyUI giris gorseli: '+str(inp))
        out=CLIPS/f'scene_{i:02}.mp4'
        # Never reuse potentially old results. Do not overwrite accepted clips without explicit user action.
        if out.exists():
            print('Mevcut klip korunuyor:',out)
            continue
        info=run_one(server,template,inp,scene.get('video_prompt_en') or scene['image_prompt_en'],
                     scene.get('negative_prompt_en',''),out,args.timeout)
        print('AI video olusturuldu:',out, '|',info)
    (CLIPS/'REVIEW_REQUIRED.txt').write_text('Uretim bitti. Tum sahnelerin hareket ve geometri kalitesini insan kontrol etmeden yukleme yapma.\n',encoding='utf-8')
    print('Uyari: ComfyUI uretim basarisi, iyi goruntu veya gercek hareket kalitesi garantisi DEGILDIR.')

if __name__=='__main__':main()
