"""YouTube AI Shorts v5 — staged automation on top of user's existing project.

No real upload or publication happens without explicit action, source review,
render review, exact account verification and content hash approval.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'src'
sys.path.insert(0,str(SRC))
from security_utils import require_local_url  # noqa: E402
import autopilot as ap  # noqa: E402
import comfy_runtime  # noqa: E402
import hw_guard  # noqa: E402
from contextlib import contextmanager  # noqa: E402
AUTO=ROOT/'outputs'/'automation'
DRAFT=ROOT/'outputs'/'content_generation'/'video_script_draft.json'
PLAN_PATH=ROOT/'outputs'/'visual_planning'/'scene_visual_plan.json'
HISTORY=AUTO/'production_history.jsonl'
VIDEO=ROOT/'outputs'/'video_render'/'shorts_draft.mp4'
REPORT=ROOT/'outputs'/'video_render'/'motion_render_report.json'
DEFAULT_REPORT=REPORT
APPROVAL=AUTO/'approval.json'
UPLOAD_INDEX=AUTO/'uploads_index.json'
RESEARCH=AUTO/'research.json'
JOBS=ROOT/'outputs'/'jobs'
ATTENTION=AUTO/'ATTENTION.txt'
LAST_RUN=AUTO/'LAST_RUN.txt'
PROGRESS=AUTO/'PROGRESS.json'
SCENE_LINE=re.compile(r'^Sahne (\d+)')
TITLES={'how_gps_works':'How Does GPS Find Your Location?',
        'satellite_signals':'How Do Satellites Guide Your Phone?',
        'gps_accuracy':'Why Is GPS So Precise?'}


def write(path,obj):
    """Atomic JSON write (temp file + replace): a crash/power loss never leaves a half-written queue/job file."""
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(tmp,path)


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


CURRENT_CHILD={'proc':None}


class StepFailed(subprocess.CalledProcessError):
    """A pipeline step exited non-zero; carries the last output lines and the full log path."""

    def __init__(self, returncode, cmd, tail, log_path=None, timed_out=False):
        super().__init__(returncode, cmd, output='\n'.join(tail))
        self.tail, self.log_path, self.timed_out = list(tail), log_path, timed_out

    def __str__(self):
        name=Path(str(self.cmd[1])).name if len(self.cmd)>1 else str(self.cmd)
        why='zaman asimi' if self.timed_out else f'cikis kodu {self.returncode}'
        return f'{name} {why}'+(f' | log: {self.log_path}' if self.log_path else '')


def _kill_tree(proc):
    if proc.poll() is not None:return
    if os.name=='nt':
        subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,timeout=60)
    else:
        proc.kill()


def progress_update(_fresh=False,**kw):
    """Live status of the running production (autonomy-status reads it). Atomic, never raises."""
    try:
        cur=read(PROGRESS) if PROGRESS.is_file() and not _fresh else {}  # a new job never inherits old fields
        cur.update(kw,updated_at=datetime.now(timezone.utc).isoformat(timespec='seconds'),pid=os.getpid())
        AUTO.mkdir(parents=True,exist_ok=True)
        tmp=PROGRESS.with_suffix('.tmp');tmp.write_text(json.dumps(cur,ensure_ascii=False,indent=1),encoding='utf-8')
        os.replace(tmp,PROGRESS)
    except (OSError,ValueError):
        pass


def step_duration_history(limit=30):
    """Median seconds per step from earlier SUCCESSFUL jobs (real measured durations)."""
    hist={}
    jobs=[j for j in list_jobs() if j.get('status') in ('uploaded','ready_for_upload','upload_failed','upload_unconfirmed')]
    for j in sorted(jobs,key=lambda j:j.get('created_at_utc') or '')[-limit:]:
        for st in j.get('steps',[]):
            if st.get('status')=='ok' and isinstance(st.get('seconds'),(int,float)):
                hist.setdefault(st['step'],[]).append(float(st['seconds']))
    import statistics
    return {k:{'median':round(statistics.median(v),1),'n':len(v)} for k,v in hist.items()}


def eta_seconds(step_names,current_index,elapsed_current,hist):
    """Remaining time estimate = median of the rest of the current step + medians of later steps (None if unknown)."""
    total=0.0
    for i,name in enumerate(step_names[current_index:],start=current_index):
        h=hist.get(name)
        if h is None:return None
        total+=max(0.0,h['median']-elapsed_current) if i==current_index else h['median']
    return round(total)


def runpy(file,*args,timeout=None,log_path=None,tail_lines=80):
    """Run a pipeline script; its output is shown live, kept in `log_path` and the tail is attached to the error."""
    import collections,threading
    cmd=[sys.executable,str(SRC/file),*map(str,args)]
    env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUTF8='1')
    tail=collections.deque(maxlen=tail_lines)
    log=None
    if log_path:
        Path(log_path).parent.mkdir(parents=True,exist_ok=True)
        log=open(log_path,'a',encoding='utf-8')
    proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,
                          text=True,encoding='utf-8',errors='replace')
    CURRENT_CHILD['proc']=proc

    def pump():
        for line in proc.stdout:
            sys.stdout.write(line);sys.stdout.flush()
            tail.append(line.rstrip('\n'))
            if log:log.write(line);log.flush()
            m=SCENE_LINE.match(line)
            if m:progress_update(scene=int(m.group(1)),scene_line=line.strip()[:200])
    reader=threading.Thread(target=pump,daemon=True);reader.start()
    timed_out=False
    try:
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out=True;_kill_tree(proc);proc.wait()
        reader.join(timeout=30)
    finally:
        CURRENT_CHILD['proc']=None
        if proc.stdout:proc.stdout.close()
        if log:log.close()
    if timed_out or proc.returncode:
        raise StepFailed(proc.returncode if not timed_out else -1,cmd,list(tail),log_path,timed_out)


def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,SRC/filename)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def youtube_service():
    return load('existing_channel','15_youtube_channel.py').service()


def channel(yt):
    # OAuth account's ACTUAL uploading channel; never infer from the login email.
    data=yt.channels().list(part='snippet',mine=True).execute(num_retries=3)
    items=data.get('items',[])
    if len(items) != 1:raise RuntimeError('OAuth oturumunda tam bir kanal dogrulanamadi.')
    return items[0]['id'],items[0]['snippet']['title']


def status():
    checks={
        'historical_4247_growth_csv':ROOT/'data/processed/youtube_dataset_model_ready_growth.csv',
        'live_research_report':RESEARCH,
        'script':DRAFT,
        'scene_plan':ROOT/'outputs/visual_planning/scene_visual_plan.json',
        'motion_qa_report':REPORT,
        'final_video':VIDEO,
        'approval':APPROVAL,
        'oauth_client':ROOT/'secrets/youtube_oauth_client.json',
        'oauth_token':ROOT/'secrets/youtube_oauth_token.json',
        'oauth_token_dpapi':ROOT/'secrets/youtube_oauth_token.dpapi',
        'ffmpeg':None,'ffprobe':None}
    for label,path in checks.items():
        found=bool(shutil.which(label)) if path is None else path.is_file()
        print(('OK  ' if found else 'YOK ')+label)
    for i in range(1,6):
        v=ROOT/f'outputs/visual_assets/motion_clips/scene_{i:02}.mp4'
        print(('OK  ' if v.exists() else 'YOK ')+v.name+' AI motion clip')
    print('Not: Status dosya varligini kontrol eder, icerik kalitesini otomatik onaylamaz.')


def archive_previous_job():
    """Copy (never delete) the current script draft, narration and scene plan before a new prepare."""
    files=[DRAFT,DRAFT.with_name('narration.txt'),ROOT/'outputs'/'visual_planning'/'scene_visual_plan.json',
           ROOT/'outputs'/'voice'/'voice_track.json']
    existing=[f for f in files if f.is_file()]
    if not existing:return None
    target=ROOT/'outputs'/'archive'/('prepare_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    target.mkdir(parents=True,exist_ok=False)
    for f in existing:
        shutil.copy2(f,target/f.name)
        if sha(f)!=sha(target/f.name):raise RuntimeError(f'Arsiv kopyasi dogrulanamadi: {f.name}')
    print('Onceki senaryo/plan arsivlendi:',target)
    return target


def produce_audio_first(draft):
    """Real TTS -> measured duration gate -> bounded shortening -> whisper; blocks the job on failure."""
    af=load('audio_first','28_audio_first.py')
    voice=load('voiceover','26_voiceover.py')
    script=load('script_gen','10_script_generation.py')
    cfg=voice.load_config()
    print('Ses oncelikli adim: gercek seslendirme ve sure kontrolu...')
    try:
        draft,track=af.produce(draft,voice,script,cfg,draft['production_constraint'])
    except af.ProductionGateError as exc:
        blocked=dict(exc.draft or draft)
        blocked['production_gate']={'status':'blocked','reason':str(exc),'attempts':exc.attempts}
        blocked['publication_status']='BLOCKED_PRODUCTION_GATE'
        write(DRAFT,blocked)
        raise SystemExit('URETIM KAPISI (yayin engellendi): '+str(exc))
    af.write_track(track)
    write(DRAFT,draft)
    DRAFT.with_name('narration.txt').write_text(draft['narration']+'\n',encoding='utf-8')
    print(f"Ses: {track['tts']['engine_used']} {track['duration_seconds']} sn (sinir {track['hard_max_seconds']}), "
          f"hizalama {track['timing']['source']} recall {track['timing']['recall']}, deneme {len(track['attempts'])}, "
          f"cikarilan cumle {len(draft.get('beats_removed',[]))}")
    for warning in track['warnings']:print('UYARI:',warning)
    return draft


def refresh_visuals(draft, source_beats):
    """Return a copy of draft whose beats take the CURRENT curated visual specs; spoken text must be identical."""
    by_text={}
    for b in source_beats:by_text.setdefault(b['text'],b)
    new=json.loads(json.dumps(draft))
    changed=[]
    for beat in new.get('beats') or []:
        src=by_text.get(beat['text'])
        if src is None:
            raise RuntimeError('Beat metni kuratorlu senaryoyla ayni degil; ses gecersiz olur, prepare gerekli: '+beat['text'])
        if beat.get('visual')!=src.get('visual'):
            changed.append(beat['beat_index'])
            beat['visual']=json.loads(json.dumps(src.get('visual')))
    return new,changed


def replan():
    """Re-plan visuals only: keeps the measured voice track, narration and subtitles; archives old plan first."""
    if not DRAFT.is_file():raise RuntimeError('Taslak yok; once prepare.')
    draft=read(DRAFT)
    if not draft.get('audio_first'):raise RuntimeError('replan yalniz ses oncelikli taslakta calisir.')
    script=load('script_gen','10_script_generation.py')
    if draft['topic'] not in script.SHORT_SCRIPTS:raise RuntimeError(f"{draft['topic']}: kuratorlu senaryo yok.")
    from asset_fingerprint import script_hash
    before=script_hash(draft)
    new,changed=refresh_visuals(draft,script.SHORT_SCRIPTS[draft['topic']]['beats'])
    if script_hash(new)!=before:raise RuntimeError('Senaryo ozeti degisti; ses/altyazi korunamaz.')
    track_path=ROOT/'outputs'/'voice'/'voice_track.json'
    if not track_path.is_file() or read(track_path).get('fingerprint',{}).get('script_sha256')!=before:
        raise RuntimeError('Olculmus ses izi bu taslaga ait degil; replan yerine prepare gerekli.')
    old_plan=read(PLAN_PATH) if PLAN_PATH.is_file() else {'scenes':[]}
    archive_previous_job()
    write(DRAFT,new)
    runpy('12_scene_visual_planner.py')
    plan=read(PLAN_PATH)
    old_by={s['scene_id']:s for s in old_plan.get('scenes',[])}
    keys=('image_prompt_en','video_prompt_en','narration_segment','engine','procedural')
    for sc in plan['scenes']:
        o=old_by.get(sc['scene_id'],{})
        same=all(o.get(k)==sc.get(k) for k in keys)
        print(f"Sahne {sc['scene_id']}: motor {sc.get('engine','varsayilan')} | "+('DEGISMEDI (mevcut varliklar korunur)' if same else 'YENI GORSEL/KLIP GEREKIR'))
    print('Degisen beat:',changed or 'yok','| Ses izi ve altyazi yeniden uretilmedi.')


def record_history(draft):
    """Append-only production history; warns when a script or topic repeats (anti-repetition input)."""
    from asset_fingerprint import script_hash
    AUTO.mkdir(parents=True,exist_ok=True)
    past=[]
    if HISTORY.is_file():
        for line in HISTORY.read_text(encoding='utf-8').splitlines():
            try:past.append(json.loads(line))
            except json.JSONDecodeError:continue
    entry={'created_at_utc':datetime.now(timezone.utc).isoformat(),'topic':draft.get('topic'),
           'title':draft.get('title'),'script_sha256':script_hash(draft),'script_mode':draft.get('script_mode'),
           'decision_type':(draft.get('decision') or {}).get('decision_type')}
    same_script=[p for p in past if p.get('script_sha256')==entry['script_sha256']]
    recent_topics=[p.get('topic') for p in past[-3:]]
    warnings=[]
    if same_script:
        warnings.append(f"Ayni senaryo daha once {len(same_script)} kez hazirlandi (tekrar riski).")
    if entry['topic'] in recent_topics:
        warnings.append('Ayni konu son 3 isten birinde var.')
    entry['repeat_warnings']=warnings
    with HISTORY.open('a',encoding='utf-8') as fh:fh.write(json.dumps(entry,ensure_ascii=False)+'\n')
    for w in warnings:print('UYARI (tekrar):',w)
    return entry


def prepare(live, topic=None, exclude=None, learned_experimental=False):
    """Decision engine -> script -> scene plan. Topic and duration band come from 27_decision_engine.

    The decision is labelled learned_model / own_channel_bandit / heuristic_exploration / manual_override;
    a heuristic or insufficient-evidence decision is never presented as a learned one.
    """
    archive_previous_job()
    engine=load('decision_engine','27_decision_engine.py')
    sg=load('script_gen','10_script_generation.py')
    # Library topics exist only as short audio-first scripts; the legacy long path keeps its own topics.
    topics=list(sg.BRIEFS) if sg.load_profile()[0] else list(sg.EXPANDED_SCENES)
    if learned_experimental and topic:raise ValueError('--learned-experimental ile --topic birlikte kullanilamaz.')
    ld=None
    try:ld=load('learned_decision','38_learned_decision.py')
    except Exception as exc:print('Ogrenen karar modulu yuklenemedi:',str(exc)[:200])  # noqa: BLE001
    mode=ld.learned_mode() if ld else 'shadow'
    use_learned=learned_experimental or (topic is None and mode=='learned_experimental')
    decision=None;fallback=None
    if use_learned:
        try:
            decision=ld.experimental_decision(topics,exclude)
            print('DENEYSEL OGRENEN KARAR (model_reliable=%s):'%decision['model_reliable'],decision['topic'],decision['evidence'])
        except Exception as exc:  # noqa: BLE001  invalid/expired/missing model or unsupported hour -> heuristic
            fallback={'requested_mode':'learned_experimental','reason':f'{type(exc).__name__}: {str(exc)[:300]}'}
            print('OGRENEN KARAR KULLANILAMADI, sezgisel yedek:',fallback['reason'])
    if decision is None:
        decision=engine.decide(topics,engine.load_config(),manual_topic=topic,exclude_topics=exclude)
        if fallback:decision['learned_fallback']=fallback
    strategy_path=engine.write_outputs(decision)
    if decision['decision_type']!='learned_experimental':
      try:  # learned engine in SHADOW mode: only logged, never changes the production decision
        shadow_row=load('learned_decision','38_learned_decision.py').shadow(decision)
        if shadow_row:print('Golge ogrenen karar:',{k:shadow_row.get(k) for k in ('status','learned_topic','learned_slot','same_topic')})
      except Exception as exc:  # noqa: BLE001
        print('Golge karar atlandi:',str(exc)[:200])
    chosen_topic=decision['topic']
    runpy('10_script_generation.py','--strategy',strategy_path,'--topic',chosen_topic)
    draft=read(DRAFT)
    draft['decision']={k:decision[k] for k in ('decision_type','learned','insufficient_evidence','topic',
                                                'duration_band','reasons','sources_not_used','created_at_utc',
                                                'excluded_topics')}
    for k in ('experimental','model_reliable','planned_duration_seconds','expected_publish_hour_tsi','evidence','learned_fallback'):
        if k in decision:draft['decision'][k]=decision[k]
    draft['strategy_caveat']=('Decision type: '+decision['decision_type']+
                              ('; insufficient evidence, exploratory choice.' if decision['insufficient_evidence'] else '.'))
    research_report=None
    if chosen_topic=='Technology':
        # Live/historical title research currently covers only the GPS storyline of this topic.
        from data_sources import DataSourceError
        try:
            research_report=load('research','16_live_youtube_research.py').research(live=live)
        except DataSourceError as exc:
            draft['live_research_summary']={'source':'not_run','reason':'Veri kaynagi kapisi: '+str(exc)[:300]}
    if research_report:
        report=research_report
        draft['title']=TITLES.get(report['chosen_angle'],draft['title'])
        draft['live_research_summary']={'source':report['source'],'topic_scope':report['topic_scope'],
                                        'chosen_angle':report['chosen_angle'],
                                        'eligible_video_count':report['eligible_video_count'],
                                        'run_timestamp':report['created_at_utc']}
        draft['description']=('An original short science explainer about GPS satellites, signal timing and navigation. '
                              'Reference for factual review: https://www.gps.gov/systems/gps/\n\n'
                              '#Shorts #GPS #Science #Technology')
    elif 'live_research_summary' not in draft:
        draft['live_research_summary']={'source':'not_run','reason':'Title research is implemented only for the Technology/GPS storyline.'}
    draft['fact_check_status']='NOT_VERIFIED'
    draft['publication_status']='REQUIRES_HUMAN_APPROVAL'
    write(DRAFT,draft)
    if draft.get('audio_first'):
        draft=produce_audio_first(draft)
    runpy('12_scene_visual_planner.py')
    record_history(read(DRAFT))
    # Any earlier approval must not silently transfer to a new script.
    for old in AUTO.glob('approval*.json') if AUTO.exists() else []:
        if not old.name.startswith('approval_superseded_'):
            old.rename(AUTO/('approval_superseded_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+old.name))
    print('\nYeni is hazir. Konu:',chosen_topic,'| Baslik:',draft['title'],'| Karar:',decision['decision_type'],
          '(kanit yetersiz)' if decision['insufficient_evidence'] else '')
    print('Sure karari:',draft.get('duration_decision',{}).get('reason'),'| sahne:',len(draft.get('scenes',[])))
    print('Siradaki: sahne gorselleri (13) -> klipler + QA (clips) -> compose; otomatik yukleme yok.')


def check_video():
    """Upload gate: a passing QA report produced for exactly this MP4 is mandatory on every path."""
    if not DRAFT.is_file() or not VIDEO.is_file():
        raise RuntimeError('Script ve video dosyasi olmadan onay verilemez.')
    draft_state=read(DRAFT)
    if draft_state.get('audio_first') and (draft_state.get('production_gate') or {}).get('status')!='audio_passed':
        raise RuntimeError('Uretim kapisi gecilmemis (ses suresi/hizalama); yukleme engellendi.')
    if REPORT is None or not REPORT.is_file():
        raise RuntimeError('Bu video icin QA raporu yok; QA olmadan onay/yukleme engellendi.')
    rep=read(REPORT)
    if rep.get('video_sha256')!=sha(VIDEO):
        raise RuntimeError('QA raporu bu videoya ait degil (SHA256 uyusmuyor); yeniden compose/QA gerekli.')
    if rep.get('preview_loop') or rep.get('visual_mode')!='video_clips':
        raise RuntimeError('Teknik onizleme / tekrar eden klipler icin yukleme engellendi.')
    if rep.get('qa_passed') is not True:
        raise RuntimeError('Otomatik QA basarisiz: '+'; '.join(rep.get('qa_failures') or ['bilinmeyen neden']))
    if rep.get('preview_only'):
        raise RuntimeError('Bu bir profil onizlemesi; yuklenemez.')
    if rep.get('human_visual_approval')!='REQUIRED':
        raise RuntimeError('Beklenmeyen QA raporu formati, guvenlik icin durduruldu.')
    return rep


def approve(expected_channel):
    check_video()
    if not expected_channel.startswith('UC'):
        raise ValueError('youtube-auth ciktisindaki UC ile baslayan kanal ID gerekli.')
    load('uploader', '14_youtube_uploader.py').validate(VIDEO, DRAFT)
    draft=read(DRAFT)
    print('\n=== YAYIN ÖNCESİ İNCELEME ===')
    print('Baslik:',draft.get('title'))
    print('Video:',VIDEO)
    print('Fakt kontrolu gereken iddialar:')
    for i,fact in enumerate(draft.get('claims_to_fact_check',[]),1):print(f'{i}. {fact}')
    print('Kaynak adayları (otomatik dogrulanmadi):',draft.get('source_candidates_not_automatically_checked',[]))
    print('Onay kapsamı: kaynaklar + telif + video sahneleri + ses + altyazı + hesap.\n')
    answer=input('BUNLARIN HEPSINI GERCEKTEN KONTROL ETTIYSEN `ONAYLIYORUM` yaz: ').strip()
    if answer!='ONAYLIYORUM':raise RuntimeError('Insan onayi yok; yukleme engellendi.')
    draft['fact_check_status']='VERIFIED'
    draft['publication_status']='APPROVED_FOR_PRIVATE_UPLOAD'
    write(DRAFT,draft)
    write(APPROVAL,{'approved_at':datetime.now(timezone.utc).isoformat(),
                    'expected_channel_id':expected_channel,
                    'video_sha256':sha(VIDEO),'script_sha256':sha(DRAFT),
                    'qa_report_sha256':sha(REPORT),
                    'approved_for':'PRIVATE_UPLOAD_ONLY',
                    'manual_visual_review':True,'manual_factual_review':True})
    print('Onay kaydedildi. Kendiliginden bir yukleme gerceklesmedi.')


def verify_approved():
    check_video()
    if not APPROVAL.exists():raise RuntimeError('Insan onayi dosyasi yok. Once approve.')
    a=read(APPROVAL)
    if a.get('approved_for')!='PRIVATE_UPLOAD_ONLY':raise RuntimeError('Onay kapsamı uyumsuz.')
    if any([sha(VIDEO)!=a['video_sha256'],sha(DRAFT)!=a['script_sha256'],sha(REPORT)!=a.get('qa_report_sha256')]):
        raise RuntimeError('Onaydan sonra video, script veya QA dosyasi degisti; yeniden onay gerekli.')
    if read(DRAFT).get('fact_check_status')!='VERIFIED':raise RuntimeError('Factual review VERIFIED degil.')
    return a


def read_index():
    return read(UPLOAD_INDEX) if UPLOAD_INDEX.exists() else {}


def _upload(mode, expected_channel, fact_status, approval=None, ask=input, yt=None, allow_duplicate_title=False, job_id=None):
    """Shared private upload path. Gates: compose QA + SHA (check_video), technical/metadata validation,
    no earlier upload of this SHA, OAuth channel == expected, no same-title video on the channel, pending lock."""
    rep=check_video()
    uploader=load('uploader','14_youtube_uploader.py')
    policy=uploader.load_policy()
    current=sha(VIDEO)
    index=read_index()
    if current in index:
        raise RuntimeError('Bu ayni video daha once yuklenmis: '+str(index[current].get('url'))+' | Tekrar upload engellendi.')
    validation=uploader.validate(VIDEO,DRAFT,rep,policy)
    yt=yt or youtube_service()
    actual_id,title=channel(yt)
    if actual_id!=expected_channel:
        uploader.log('channel_mismatch',actual=actual_id,expected=expected_channel)
        raise RuntimeError(f'Yanlis OAuth kanali: {title} ({actual_id}).')
    print('Dogrulanan kanal:',title,'|',actual_id)
    recent=uploader.recent_uploads(yt,actual_id,int(policy.get('upload',{}).get('duplicate_title_check_recent',25)))
    same=[v for v in recent if v[1]==validation['title']]
    if same and not allow_duplicate_title:
        raise RuntimeError('Kanalda ayni baslikli video var: '+', '.join(v[0] for v in same)+
                           ' | Bilincli ise --allow-duplicate-title.')
    print(f"Yuklenecek: {validation['title']} | {validation['duration_seconds']:.2f} sn | "
          f"{validation['width']}x{validation['height']} | kategori {validation['category_id']} | mod {mode} | PRIVATE")
    if ask is not None:
        token='PRIVATE TEST '+current[:8] if mode=='private_integration_test' else 'PRIVATE'
        if ask(f'Gizli yukleme icin tam olarak `{token}` yaz: ').strip()!=token:
            raise RuntimeError('Gizli yukleme onayi verilmedi.')
    AUTO.mkdir(parents=True,exist_ok=True)
    pending=AUTO/'upload_pending.json'
    try:
        with pending.open('x',encoding='utf-8') as stream:
            json.dump({'video_sha256':current,'channel_id':actual_id,'title':validation['title'],'mode':mode,
                       'started_at':datetime.now(timezone.utc).isoformat()},stream)
    except FileExistsError as exc:
        raise RuntimeError('Bekleyen veya sonucu belirsiz yukleme var: once `python auto_shorts.py upload-reconcile`.') from exc
    try:
        if current in read_index() or (approval is not None and verify_approved()!=approval):
            raise RuntimeError('Video zaten yuklendi veya onay degisti.')
    except Exception:
        pending.unlink()
        raise
    from asset_fingerprint import script_hash
    draft=read(DRAFT)
    extra={'fact_check_status':fact_status,'script_sha256':script_hash(draft),'qa_report_sha256':sha(REPORT),
           'qa_passed':True,'topic':draft.get('topic'),'decision_type':(draft.get('decision') or {}).get('decision_type'),
           'public_allowed':False,'job_id':job_id,
           # every upload on this path is PRIVATE: no audience, so views are not a content-performance signal
           'performance_signal':False}
    try:
        uploader.log('private_upload_started',video_sha256=current,channel_id=actual_id,mode=mode)
        out=uploader.upload(yt,VIDEO,validation,actual_id,current,mode=mode,extra=extra,policy=policy)
        index=read_index()
        index[current]=out
        uploader.write_json(UPLOAD_INDEX,index)
    except Exception as exc:
        uploader.log('private_upload_unconfirmed',error_type=type(exc).__name__,
                     http_status=getattr(getattr(exc,'resp',None),'status',None))
        raise RuntimeError('Yukleme sonucu belirsiz. `python auto_shorts.py upload-reconcile` ile kanali kontrol edin; '
                           'bekleyen kayit silinmedi.') from exc
    pending.unlink()
    v=out.get('api_verification',{})
    print('YouTube gizli upload TAMAM:',out['url'],'| API dogrulama:','OK' if v.get('verified') else 'EKSIK '+json.dumps(v))
    try:
        load('channel_stats','15_youtube_channel.py').snapshot_ids(yt,actual_id,[out['video_id']])
    except Exception as exc:
        uploader.log('snapshot_failed_after_upload',error_type=type(exc).__name__)
        print('Ilk snapshot alinamadi. Yukleme kaydi tamamlandi, snapshot komutunu tekrar deneyin.')
    return out


def upload_private(confirm, integration_test=False, channel_id=None, allow_duplicate_title=False, ask=input, yt=None):
    if not confirm:raise RuntimeError('Gercek upload icin --confirm-upload parametresi sart.')
    if integration_test:
        # Explicit, recorded test mode: private only, bounded count, fact check NOT required (it is recorded as
        # NOT_VERIFIED and such an upload can never be made public). Other safety checks stay unchanged.
        it=load('uploader','14_youtube_uploader.py').load_policy().get('private_integration_test',{})
        if not it.get('enabled'):raise RuntimeError('Private entegrasyon testi politikada kapali.')
        if not (channel_id or '').startswith('UC'):raise ValueError('--channel-id UC... gerekli (youtube-auth ciktisi).')
        used=sum(1 for r in read_index().values() if r.get('mode')=='private_integration_test')
        if used>=int(it.get('max_uploads',1)):
            raise RuntimeError(f'Entegrasyon testi hakki doldu ({used}/{it.get("max_uploads",1)}); yeni yetki gerekli.')
        return _upload('private_integration_test',channel_id,read(DRAFT).get('fact_check_status','NOT_VERIFIED'),
                       None,ask,yt,allow_duplicate_title)
    approval=verify_approved()
    return _upload('approved_private',approval['expected_channel_id'],'VERIFIED',approval,ask,yt,allow_duplicate_title)


def upload_reconcile(yt=None):
    """Resolve an interrupted upload without re-uploading: look for the pending title on the channel."""
    pending=AUTO/'upload_pending.json'
    if not pending.is_file():
        print('Bekleyen yukleme yok.');return None
    p=read(pending)
    uploader=load('uploader','14_youtube_uploader.py')
    yt=yt or youtube_service()
    actual_id,_=channel(yt)
    if actual_id!=p['channel_id']:raise RuntimeError('OAuth kanali bekleyen kayittaki kanal degil.')
    started=datetime.fromisoformat(p['started_at'].replace('Z','+00:00'))
    found=[v for v in uploader.recent_uploads(yt,actual_id,25)
           if v[1]==p.get('title') and v[2] and datetime.fromisoformat(v[2].replace('Z','+00:00'))>=started.replace(microsecond=0)]
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    if found:
        video_id=found[0][0]
        rec={'video_id':video_id,'url':f'https://www.youtube.com/watch?v={video_id}','uploaded_at':found[0][2],
             'channel_id':actual_id,'video_sha256':p['video_sha256'],'mode':p.get('mode'),'title':p.get('title'),
             'reconciled':True,'public_allowed':False,
             'api_verification':uploader.verify_upload(yt,video_id,actual_id,p.get('title'))}
        rec['privacy']=rec['api_verification'].get('privacy')
        index=read_index();index[p['video_sha256']]=rec;uploader.write_json(UPLOAD_INDEX,index)
        resolution='found'
        print('Kesilen yukleme kanalda bulundu ve kaydedildi:',rec['url'])
    else:
        resolution='not_found'
        print('Kanalda eslesen video yok; yukleme tamamlanmamis. Yeniden yukleme guvenli.')
    pending.rename(AUTO/f'upload_pending_resolved_{stamp}.json')
    uploader.log('pending_reconciled',resolution=resolution)
    return resolution


def upload_check():
    """Read-only readiness check before the first real upload: packages, OAuth files (existence only, never
    read), policy, QA gate and technical/metadata validation. Makes no API call and uploads nothing."""
    import importlib
    ok=True
    for mod,pkg in (('googleapiclient','google-api-python-client'),('google_auth_oauthlib','google-auth-oauthlib'),
                    ('google_auth_httplib2','google-auth-httplib2')):
        try:
            m=importlib.import_module(mod);print('OK  ',pkg,getattr(m,'__version__',''))
        except ImportError:
            ok=False;print('YOK ',pkg,'(kurulum kullanici onayi ister)')
    client=ROOT/'secrets'/'youtube_oauth_client.json'
    print(('OK   ' if client.is_file() else 'YOK  ')+'secrets/youtube_oauth_client.json (icerik okunmadi)')
    ok&=client.is_file()
    tok=[p.name for p in (ROOT/'secrets'/'youtube_oauth_token.dpapi',ROOT/'secrets'/'youtube_oauth_token.json') if p.is_file()]
    print('Token:',', '.join(tok) if tok else 'yok (ilk youtube-auth tarayici onayi ister)')
    policy=load('uploader','14_youtube_uploader.py').load_policy()
    it=policy.get('private_integration_test',{})
    used=sum(1 for r in read_index().values() if r.get('mode')=='private_integration_test')
    print(f"Politika: entegrasyon testi {'ACIK' if it.get('enabled') else 'KAPALI'} ({used}/{it.get('max_uploads')}), "
          f"otomatik yukleme {'ACIK' if policy.get('autonomous_private_upload',{}).get('enabled') else 'KAPALI'}, "
          f"public {'ACIK' if policy.get('public_publish',{}).get('enabled') else 'KAPALI'}")
    rep=check_video()
    v=load('uploader','14_youtube_uploader.py').validate(VIDEO,DRAFT,rep,policy)
    print(f"Video: {sha(VIDEO)[:12]}.. QA gecti | {v['duration_seconds']:.2f} sn | {v['width']}x{v['height']} | "
          f"ses {v['audio_codec']} | kategori {v['category_id']} | etiketler {v['tags']}")
    print('Baslik:',v['title']);print('Aciklama:',v['description'].replace('\n',' / '))
    print('Kaynak dogrulama:',read(DRAFT).get('fact_check_status'),'(public icin VERIFIED sart)')
    print('HAZIR' if ok else 'EKSIK: yukaridaki YOK satirlari giderilmeli')
    return ok


def autonomous_upload(yt=None):
    """Upload step of `run --upload`: same gates as autopilot (authorization window, STOP/revoke, TSI daily
    limit, verified channel). Private only; never public; never opens a browser for OAuth."""
    policy=load('uploader','14_youtube_uploader.py').load_policy()
    now=datetime.now(timezone.utc)
    try:
        auto=ap.authorization(policy,now)
    except ap.AutopilotStop as exc:
        print('Otomatik yukleme yapilmadi:',exc);return 'skipped_policy'
    remaining,limit,done=ap.remaining_today(policy,read_index(),now)
    if remaining<=0:
        print(f'Gunluk otomatik yukleme siniri dolu ({done}/{limit}).');return 'skipped_daily_cap'
    fact=read(DRAFT).get('fact_check_status','NOT_VERIFIED')
    if auto.get('requires_fact_check_verified',True) and fact!='VERIFIED':
        raise RuntimeError('Otomatik yukleme: kaynak dogrulamasi VERIFIED degil; durduruldu.')
    yt=yt or load('existing_channel','15_youtube_channel.py').service(interactive=False)
    _upload(ap.MODE,auto['expected_channel_id'],fact,None,None,yt)
    return 'uploaded'


# ====================================================================== unattended production (autopilot)
BENIGN_STOPS={'daily_cap','not_slot_time','slot_done','schedule_disabled','outside_window','no_topic_left','nothing_due'}
QUIET_STOPS={'not_slot_time','slot_done','schedule_disabled','outside_window','nothing_due'}
SYSTEMIC_STOPS={'preflight_failed','systemic_error'}  # exit 6: fix the system before any new topic
THERMAL_STOPS={'thermal','thermal_start','memory','memory_start'}  # exit 7: hardware safety (GPU heat or RAM)
STEP_TIMEOUTS={'images':2400,'clips':5400,'compose':900}
SCENE_QA_REPORT=ROOT/'outputs'/'visual_assets'/'scene_qa_report.json'
ASSET_MANIFEST=ROOT/'outputs'/'visual_assets'/'visual_asset_manifest.json'
ACTIVE_GUARD={'monitor':None}
# Errors no other topic can fix (missing model/file/package, ComfyUI unreachable, out of memory, disk...).
INFRA_PATTERN=re.compile(
    r'(whisper modeli yok|kokoro .*(yok|yuklenemiyor)|kokoro_onnx|modulenotfounderror|importerror|no module named|'
    r'filenotfounderror|no such file or directory|ffmpeg.*(bulunamadi|not found)|ffprobe.*(bulunamadi|not found)|'
    r'connection ?refused|max retries exceeded|urlerror|newconnectionerror|comfyui (zaman asiminda|calismiyor|baglanti)|'
    r'out of memory|outofmemory|cuda error|no space left|permissionerror|access is denied|zaman asimi|'
    r'is akisinin model|model/dugum|donanim guvenligi)',re.I)
CAUSES=(('hareket','static'),('donmus','frozen'),('isik degisimi','exposure_drift'),('titreme','flicker'),
        ('karanlik','dark'),('neredeyse ayni','duplicate'),('on kontrol','image_precheck'),
        ('uretim hatasi','generation_error'),('sure','duration'))


def _recent(path,since):
    return path.is_file() and (since is None or datetime.fromtimestamp(path.stat().st_mtime,timezone.utc)>=since)


def failure_details(step,exc,since=None):
    """Real cause of a failed step: structured reports first (scene QA / image manifest), then the log tail."""
    details=[]
    if step=='clips' and _recent(SCENE_QA_REPORT,since):
        for sc in read(SCENE_QA_REPORT).get('scenes',[]):
            if sc.get('status')!='passed':
                fb=sc.get('fallback') or {}
                details.append(f"sahne {sc['scene_id']}: {sc.get('status')} - {sc.get('reason')}"
                               +(f" (alternatif: {fb.get('to')})" if fb else ''))
    if step=='images' and _recent(ASSET_MANIFEST,since):
        for it in read(ASSET_MANIFEST).get('items',[]):
            if it.get('status') in ('failed','precheck_failed'):
                details.append(f"sahne {it.get('scene_number')}: {it.get('status')} - {it.get('error')}")
    tail=getattr(exc,'tail',None) or []
    if not details:
        hits=[l.strip() for l in tail if re.search(r'(error|exception|hata|traceback|systemexit|kapisi|yok:|basarisiz|'
                                                   r'bulunamadi|gecemedi)',l,re.I)]
        details=hits[-4:] or [l.strip() for l in tail if l.strip()][-3:] or [f'{type(exc).__name__}: {str(exc)[:400]}']
    text=' | '.join(details)+' | '+str(exc)+' | '+' '.join(tail[-20:])
    category='systemic' if INFRA_PATTERN.search(text) else 'content'
    if step=='clips' and details and all('uretim hatasi' in d for d in details):category='systemic'
    causes=sorted({c for key,c in CAUSES for d in details if key in d})
    signature=f"{step}|{category}|"+(','.join(causes) if causes else re.sub(r'[0-9.]+','#',details[0])[:80])
    return {'step':step,'category':category,'details':details[:12],'signature':signature,
            'log':str(getattr(exc,'log_path','') or '') or None,'exit_code':getattr(exc,'returncode',None)}


def job_dir(job):return JOBS/job['job_id']


def job_write(job):
    job['updated_at_utc']=datetime.now(timezone.utc).isoformat()
    write(job_dir(job)/'job.json',job)


def list_jobs():
    out=[]
    for p in sorted(JOBS.glob('*/job.json')) if JOBS.is_dir() else []:
        try:out.append(read(p))
        except (OSError,ValueError):continue
    return out


QUEUED=('ready_for_upload','upload_failed')          # persistent upload queue = job folders in these states
PENDING=QUEUED+('upload_unconfirmed',)                # counted against new production (never re-produced)


def upload_queue(now=None,due_only=True):
    """Persistent upload queue (survives reboot: job.json + shorts.mp4 on disk), oldest first.
    due_only: skip jobs still waiting for their retry/backoff time."""
    out=[]
    for j in list_jobs():
        if j.get('status') not in QUEUED or not (job_dir(j)/'shorts.mp4').is_file():continue
        nxt=ap.parse_time(j.get('next_upload_at'))
        if due_only and now is not None and nxt is not None and now<nxt:continue
        out.append(j)
    return sorted(out,key=lambda j:(j.get('queued_at') or j.get('created_at_utc') or '',j['job_id']))


def pending_uploads():
    return [j for j in list_jobs() if j.get('status') in PENDING and (job_dir(j)/'shorts.mp4').is_file()]


def ready_jobs(max_upload_attempts=2):  # kept for older callers
    return upload_queue()


def blocked_topics(min_failures=2):
    """Topics in a finished/ready job, plus topics that failed production repeatedly (no endless retries)."""
    jobs=list_jobs()
    out={j.get('topic') for j in jobs if j.get('status') in ('ready_for_upload','upload_failed','upload_unconfirmed','uploaded','upload_blocked')}
    fails={}
    for j in jobs:
        # A systemic failure (missing model, ComfyUI down...) says nothing about the topic: not counted.
        systemic=(j.get('failure') or {}).get('category')=='systemic' or bool(INFRA_PATTERN.search(str(j.get('error') or '')))
        if j.get('status')=='failed' and j.get('topic') and not systemic:fails[j['topic']]=fails.get(j['topic'],0)+1
    out|={t for t,n in fails.items() if n>=min_failures}
    return {t for t in out if t}


def job_sources():
    src=[('video_script_draft.json',DRAFT),('narration.txt',DRAFT.with_name('narration.txt')),
         ('scene_visual_plan.json',PLAN_PATH),('voice_track.json',ROOT/'outputs'/'voice'/'voice_track.json'),
         ('decision.json',ROOT/'outputs'/'decision'/'decision.json'),
         ('scene_qa_report.json',ROOT/'outputs'/'visual_assets'/'scene_qa_report.json'),
         ('visual_asset_manifest.json',ROOT/'outputs'/'visual_assets'/'visual_asset_manifest.json'),
         ('motion_render_report.json',REPORT)]
    track=ROOT/'outputs'/'voice'/'voice_track.json'
    if track.is_file():
        t=read(track)
        for key in ('wav','srt'):
            if t.get(key):
                path=Path(t[key]);path=path if path.is_absolute() else ROOT/path
                src.append(('voice'+path.suffix,path))
    return src


def save_job_files(job, include_video, since=None):
    """Copy this job's artifacts into its own folder (copies, verified by SHA256). Files older than the job's
    start are not copied as if they belonged to it."""
    d=job_dir(job);d.mkdir(parents=True,exist_ok=True)
    files=dict(job.get('files') or {})
    items=job_sources()+([('shorts.mp4',VIDEO)] if include_video else [])
    for name,path in items:
        if not path.is_file():continue
        if since and datetime.fromtimestamp(path.stat().st_mtime,timezone.utc)<since:continue
        shutil.copy2(path,d/name)
        digest=sha(path)
        if sha(d/name)!=digest:raise RuntimeError(f'Is kopyasi dogrulanamadi: {name}')
        files[name]=digest
    job['files']=files
    job_write(job)


def preserve_current_video():
    """Keep the previous final video (e.g. an already uploaded one) before a new compose overwrites it."""
    if not VIDEO.is_file():return None
    digest=sha(VIDEO)
    target=ROOT/'outputs'/'archive'/'videos'/digest[:16]
    if (target/VIDEO.name).is_file():return target
    target.mkdir(parents=True,exist_ok=True)
    for f in (VIDEO,REPORT,DRAFT):
        if f.is_file():shutil.copy2(f,target/f.name)
    if sha(target/VIDEO.name)!=digest:raise RuntimeError('Onceki video arsiv kopyasi dogrulanamadi.')
    return target


@contextmanager
def job_paths(d):
    """Point the upload gates at the job's own copies (video, script, QA report)."""
    global VIDEO,DRAFT,REPORT
    saved=(VIDEO,DRAFT,REPORT)
    VIDEO,DRAFT,REPORT=d/'shorts.mp4',d/'video_script_draft.json',d/'motion_render_report.json'
    try:yield
    finally:VIDEO,DRAFT,REPORT=saved


def notify(kind, message):
    """User-visible notice without any network service: ATTENTION.txt (the scheduler wrapper also shows a toast)."""
    AUTO.mkdir(parents=True,exist_ok=True)
    line=f"{datetime.now(ap.TSI).strftime('%Y-%m-%d %H:%M')} TSI [{kind}] {message}\n"
    with ATTENTION.open('a',encoding='utf-8') as fh:fh.write(line)
    print('DIKKAT:',line.strip())


def produce_job(job, excluded, server, steps_override=None):
    """decision -> script/voice -> plan -> images -> clips+QA -> compose -> gate. Returns True when uploadable.
    A failed step records its REAL cause (QA report / image manifest / log tail) in job['failure']."""
    import time
    started=datetime.now(timezone.utc)
    preserve_current_video()
    logs=job_dir(job)/'logs'
    steps=steps_override or [
        ('prepare',lambda:prepare(False,None,excluded)),
        ('images',lambda:runpy('13_visual_asset_generator.py','--server',server,timeout=STEP_TIMEOUTS['images'],
                               log_path=logs/'images.log')),
        ('clips',lambda:runpy('25_scene_qa.py','--server',server,timeout=STEP_TIMEOUTS['clips'],
                              log_path=logs/'clips.log')),
        ('compose',lambda:runpy('18_motion_assembler.py',timeout=STEP_TIMEOUTS['compose'],log_path=logs/'compose.log')),
        ('upload_gate',check_video)]
    policy=load('uploader','14_youtube_uploader.py').load_policy()
    guard=ACTIVE_GUARD['monitor']
    names=[n for n,_ in steps];hist=step_duration_history()
    progress_update(_fresh=True,state='producing',job_id=job['job_id'],topic=None,steps=names,history_seconds=hist,
                    job_started_at=started.isoformat(timespec='seconds'))
    for idx,(name,fn) in enumerate(steps):
        ap.authorization(policy,datetime.now(timezone.utc))  # STOP / revoke / window between every step
        if guard is not None:
            guard.wait_until_safe()  # thermal pause between steps; ThermalStop propagates (not a content failure)
        t=time.time()
        progress_update(step=name,step_index=idx+1,steps_total=len(steps),step_started_at=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                        scene=None,scene_line=None,eta_seconds=eta_seconds(names,idx,0.0,hist),topic=job.get('topic'))
        try:
            fn()
        except (Exception,SystemExit) as exc:
            progress_update(state='failed',step=name)
            thermal=isinstance(exc,hw_guard.ThermalStop) or (guard is not None and guard.state in ('emergency','stop'))
            failure=failure_details(name,exc,started)
            kind=hw_guard.stop_kind(guard.policy.reason if guard is not None and guard.policy.reason else str(exc)) \
                if thermal else None
            if thermal:failure.update(category=kind,signature=f'{name}|{kind}')
            job['steps'].append({'step':name,'status':'failed','seconds':round(time.time()-t,2),
                                 'error':f'{type(exc).__name__}: {str(exc)[:400]}','details':failure['details'],
                                 'log':failure['log'],'exit_code':failure['exit_code']})
            job['status']=('stopped_memory' if kind=='memory' else 'stopped_thermal') if thermal else 'failed'
            job['failure']=failure
            job['error']=(f"{name}: "+'; '.join(failure['details']))[:700]
            if DRAFT.is_file() and datetime.fromtimestamp(DRAFT.stat().st_mtime,timezone.utc)>=started:
                job['topic']=read(DRAFT).get('topic');job['title']=read(DRAFT).get('title')
            save_job_files(job,False,since=started)
            if thermal:
                raise hw_guard.ThermalStop(guard.policy.reason if guard is not None and guard.policy.reason
                                           else str(exc)) from exc
            return False
        job['steps'].append({'step':name,'status':'ok','seconds':round(time.time()-t,2)})
        if name=='prepare':
            d=read(DRAFT)
            job.update(topic=d.get('topic'),title=d.get('title'),
                       decision_type=(d.get('decision') or {}).get('decision_type'),
                       decision_note='heuristic_exploration: ogrenilmis model karari DEGIL' if
                       (d.get('decision') or {}).get('decision_type')=='heuristic_exploration' else None)
        job_write(job)
    save_job_files(job,True,since=started)
    # Enters the persistent upload queue: video SHA256, QA/compose reports and metadata are in the job folder.
    progress_update(state='finished',step=None,eta_seconds=0,topic=job.get('topic'))
    job.update(status='ready_for_upload',queued_at=datetime.now(timezone.utc).isoformat(),
               video_sha256=(job.get('files') or {}).get('shorts.mp4'),next_upload_at=None,
               queue_files=sorted(job.get('files') or {}))
    job_write(job)
    return True


def upload_job(job, auto, yt, qcfg=None, now=None):
    """Upload ONE queued job. Returns 'uploaded' | 'already' | 'network' | 'api_error' | 'unconfirmed' | 'blocked'.
    Network errors keep the job queued (retry after offline_retry_minutes, attempt not counted); API errors back off;
    an interrupted upload stays 'upload_unconfirmed' until upload-reconcile. A video is never uploaded twice."""
    qcfg=qcfg or ap.QUEUE_DEFAULTS
    now=now or datetime.now(timezone.utc)
    d=job_dir(job);video=d/'shorts.mp4'
    expected=job.get('video_sha256') or (job.get('files') or {}).get('shorts.mp4')
    current=sha(video) if video.is_file() else None
    if current is None or (expected and current!=expected):
        job.update(status='upload_blocked',error='kuyruktaki video eksik veya SHA256 degismis; yuklenmez')
        job_write(job);return 'blocked'
    rec=read_index().get(current)
    if rec:  # already on the channel (e.g. reconciled after a crash): never upload again
        job.update(status='uploaded',upload={'video_id':rec.get('video_id'),'url':rec.get('url'),
                   'uploaded_at':rec.get('uploaded_at'),'reconciled':True})
        job_write(job);return 'already'
    job['upload_attempts']=int(job.get('upload_attempts',0))+1;job_write(job)
    with job_paths(d):
        try:
            out=_upload(ap.MODE,auto['expected_channel_id'],read(DRAFT).get('fact_check_status','NOT_VERIFIED'),
                        None,None,yt,False,job['job_id'])
        except Exception as exc:
            err=f'{type(exc).__name__}: {str(exc)[:400]}'
            job.setdefault('errors',[]).append(err)
            if (AUTO/'upload_pending.json').is_file():
                job['status']='upload_unconfirmed';job_write(job);return 'unconfirmed'
            if ap.is_network_error(exc):
                job['upload_attempts']-=1
                job['upload_network_errors']=int(job.get('upload_network_errors',0))+1
                job.update(status='ready_for_upload',next_upload_at=ap.retry_after(job,now,qcfg,True))
                job_write(job);return 'network'
            job['upload_api_errors']=int(job.get('upload_api_errors',0))+1
            if 'allow-duplicate-title' in str(exc) or job['upload_api_errors']>=int(qcfg['max_api_error_attempts']):
                job['status']='upload_blocked'  # needs a person; the video is kept, never deleted
            else:
                job.update(status='ready_for_upload',next_upload_at=ap.retry_after(job,now,qcfg,False))
            job_write(job)
            return 'api_error'
    result=load('uploader','14_youtube_uploader.py').OUT/'upload_result.json'
    if result.is_file():shutil.copy2(result,d/'upload_result.json')
    v=out.get('api_verification',{})
    job.update(status='uploaded',next_upload_at=None,upload={'video_id':out.get('video_id'),'url':out.get('url'),
               'uploaded_at':out.get('uploaded_at'),'verified':bool(v.get('verified')),'privacy':v.get('privacy')})
    job_write(job)
    return 'uploaded'


def channel_cache_path():
    return AUTO/'channel_titles_cache.json'


def read_channel_cache():
    p=channel_cache_path()
    try:return read(p)
    except (OSError,ValueError):return {}


def _write_run(run, path):
    run['finished_at_utc']=datetime.now(timezone.utc).isoformat()
    write(path,run)
    lines=[f"Son otonom calisma: {run['started_at_utc']} -> {run['finished_at_utc']} | sonuc: {run.get('result')} | kod {run.get('exit_code')}"]
    c=run.get('counter')
    if c:lines.append(f"Gunluk sayac (TSI {c.get('day_tsi')}): baslangic {c.get('start')} -> bitis {c.get('end','?')}")
    for j in run.get('jobs',[]):
        lines.append(f"- {j.get('job_id')} | {j.get('topic')} | {j.get('status')} | {(j.get('upload') or {}).get('url','')}")
        f=j.get('failure') or {}
        if f:
            lines.append(f"    neden [{f.get('category')}] adim {f.get('step')}"+(f" (kod {f.get('exit_code')})" if f.get('exit_code') is not None else ''))
            for d in f.get('details',[])[:8]:lines.append(f"      {d}")
            if f.get('log'):lines.append(f"      log: {f['log']}")
        elif j.get('error'):lines.append(f"    hata: {j['error']}")
    for e in run.get('events',[]):lines.append(f"* {e}")
    if run.get('preflight') and not run['preflight'].get('ok'):
        lines.append('On kontrol HATALARI: '+'; '.join(run['preflight'].get('failed',[])))
    hw=run.get('hardware')
    if isinstance(hw,dict) and 'samples' in hw:
        def mx(k):
            v=hw.get(k);return v.get('max') if isinstance(v,dict) else v
        cpu=(hw.get('cpu_temperature') or {})
        lines.append(f"Donanim: GPU max {mx('gpu_temp_c')} C | VRAM max {mx('vram_used_mib')}/{hw.get('vram_total_mib')} MiB | "
                     f"guc max {mx('power_w')} W | RAM min bos {hw.get('ram_available_mb_min')} MB | "
                     f"CPU sicakligi: {cpu.get('value_c') if cpu.get('value_c') is not None else 'okunamadi'} | "
                     f"durum {hw.get('final_state')} | ornek {hw.get('samples')}")
        for ev in hw.get('events',[]):lines.append(f"  termal: {ev.get('from')} -> {ev.get('to')} ({ev.get('reason')})")
    lines.append('Ayrinti: '+str(path))
    LAST_RUN.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def _write_check(run):
    """One line per scheduler wake in SCHEDULER_CHECK.txt (last 200 kept). LAST_RUN.txt stays the last real run."""
    try:
        p=AUTO/'SCHEDULER_CHECK.txt';AUTO.mkdir(parents=True,exist_ok=True)
        old=p.read_text(encoding='utf-8').splitlines()[-199:] if p.is_file() else []
        ev=' ; '.join(e for e in run.get('events',[]) if 'sayac' not in e)[:300]
        line=(f"{datetime.now(ap.TSI).strftime('%Y-%m-%d %H:%M:%S')} TSI | {'zamanlayici' if run.get('scheduled') else 'manuel'}"
              f"{' acilis' if run.get('startup') else ''} | {run.get('result')} | kod {run.get('exit_code')}"+(f' | {ev}' if ev else ''))
        tmp=p.with_suffix('.tmp');tmp.write_text('\n'.join(old+[line])+'\n',encoding='utf-8');os.replace(tmp,p)
    except OSError:
        pass


def upload_phase(policy,auto,qcfg,now,run,ctx,chan,online,force_net=False,max_uploads=None):
    """Upload queued videos oldest-first. Needs the network; never starts ComfyUI/GPU work.
    Offline -> nothing uploaded, reported, re-checked after offline_retry_minutes (forced at start-up/slot/manual)."""
    queue=upload_queue(now())
    unconfirmed=(AUTO/'upload_pending.json').is_file()  # interrupted upload: reconcile before anything else
    if (not queue and not unconfirmed) or ctx.get('stop_uploads'):return 0
    remaining=ap.remaining_today(policy,read_index(),now())[0]
    if remaining<=0:
        run['events'].append(f'kuyrukta {len(queue)} video: bugunku yukleme siniri dolu, yarin yuklenecek');return 0
    if ctx.get('online') is None:
        if not ap.net_check_due(ap.read_state(),now(),qcfg,force_net):
            nxt=(ap.read_state().get('net') or {}).get('next_check_at')
            run['events'].append(f'kuyrukta {len(queue)} video; sonraki baglanti kontrolu {nxt}');return 0
        ctx['online']=bool(online())
        net=ap.record_net(ctx['online'],now(),qcfg)
        ctx['first_offline']=not ctx['online'] and net.get('offline_since')==net.get('last_check_at')
        if not ctx['online']:
            nxt=ap.parse_time(net['next_check_at']).astimezone(ap.TSI).strftime('%H:%M')
            run['events'].append(f'internet yok: kanal bilgisi dogrulanamadi; kuyrukta {len(queue)} video bekliyor; '
                                 f'sonraki kontrol {nxt} TSI')
            run['channel_verified']=False
            return 0
    if not ctx['online']:return 0
    if not ctx.get('verified'):
        try:
            ctx['yt']=ctx.get('yt') or chan.service(interactive=False)
            actual,ch_title=channel(ctx['yt'])
        except chan.AuthRequired as exc:
            ctx['auth_error']=str(exc);ctx['stop_uploads']=True;notify('oauth',str(exc))
            run['events'].append(f'OAuth yeniden yetki gerekli; {len(queue)} video kuyrukta korunuyor');return 0
        except Exception as exc:
            if not ap.is_network_error(exc):raise
            ctx['online']=False;ap.record_net(False,now(),qcfg)
            run['events'].append(f'baglanti kanal dogrulamasinda kesildi ({type(exc).__name__}); kuyruk korunuyor');return 0
        if actual!=auto['expected_channel_id']:
            raise ap.AutopilotStop(f'OAuth kanali beklenen kanal degil: {ch_title} ({actual}).','wrong_channel')
        ctx['verified']=True;run['channel_verified']=True
        run['events'].append(f'kanal dogrulandi: {ch_title} ({actual})')
        try:
            uploader=load('uploader','14_youtube_uploader.py')
            write(channel_cache_path(),{'channel_id':actual,'fetched_at':now().isoformat(),
                                        'titles':[v[1] for v in uploader.recent_uploads(ctx['yt'],actual,50)]})
        except Exception as exc:  # noqa: BLE001 - cache only
            run['events'].append(f'kanal basliklari onbellege alinamadi: {type(exc).__name__}')
        if (AUTO/'upload_pending.json').is_file():
            run['events'].append('yarim kalan yukleme uzlastirildi: '+str(upload_reconcile(ctx['yt'])))
            for jb in list_jobs():
                if jb.get('status')=='upload_unconfirmed':
                    sha_video=jb.get('video_sha256') or (jb.get('files') or {}).get('shorts.mp4')
                    rec=read_index().get(sha_video) if sha_video else None
                    jb['status']='uploaded' if rec else 'ready_for_upload'
                    if rec:jb['upload']={'video_id':rec.get('video_id'),'url':rec.get('url'),'reconciled':True}
                    job_write(jb)
            queue=upload_queue(now())
    done=0
    for job in queue:
        if max_uploads is not None and done>=max_uploads:break
        ap.authorization(policy,now())  # STOP / revoke / window end checked before EVERY upload
        if ap.remaining_today(policy,read_index(),now())[0]<=0:break
        res=upload_job(job,auto,ctx['yt'],qcfg,now())
        run['jobs'].append({k:job.get(k) for k in ('job_id','topic','status','upload','error','failure')})
        run.setdefault('upload_results',[]).append(f"{job['job_id']}: {res}")
        if res=='uploaded':done+=1
        elif res=='network':
            ctx['online']=False;ap.record_net(False,now(),qcfg)
            run['events'].append('yukleme sirasinda baglanti kesildi; video kuyrukta, tekrar denenecek');break
        elif res=='unconfirmed':
            ctx['stop_uploads']=True
            msg='yukleme dogrulanamadi; kanal dogrulandiginda otomatik uzlastirilacak (yeniden yukleme yok)'
            run['events'].append(msg);notify('yukleme',f"{job['job_id']}: {msg}");break
    return done


def start_production_checks(run,holder,hw_check=None):
    """Before any GPU work: dependency pre-check (systemic -> stop), thermal start check, then the monitor."""
    hw_check=hw_check or {}
    pf=(hw_check.get('preflight') or (lambda:load('preflight','preflight.py').run_all()))()
    run['preflight']={'ok':pf['ok'],'failed':pf['failed']}
    if not pf['ok']:
        raise ap.AutopilotStop('On kontrol basarisiz: '+'; '.join(pf['failed'])[:500]+' -> uretim baslatilmadi.',
                               'preflight_failed')
    cfg=hw_check.get('config') or hw_guard.load_config()
    if not cfg.get('enabled',True):
        run['hardware']={'monitoring':'KAPALI (config/hardware_safety.json)'}
        return None
    start=(hw_check.get('check_start') or (lambda:hw_guard.check_start(cfg)))()
    run['hardware_start']={'ok':start['ok'],'problems':start['problems'],'samples':start['samples']}
    if not start['ok']:
        mem=bool(start['problems']) and all(hw_guard.is_memory_reason(p) for p in start['problems'])
        raise ap.AutopilotStop('Donanim baslangic kontrolu: '+'; '.join(start['problems']),
                               'memory_start' if mem else 'thermal_start')
    holder['cpu_temperature']=(hw_check.get('cpu') or (lambda:hw_guard.cpu_temperature(cfg)))()

    def emergency(state,reason):
        proc=CURRENT_CHILD.get('proc')
        if proc is not None:_kill_tree(proc)
        holder['emergency_actions']=comfy_runtime.emergency_stop(holder.get('comfy'))
        notify('bellek' if hw_guard.stop_kind(reason)=='memory' else 'sicaklik',
               f'ACIL DURDURMA: {reason} | {holder["emergency_actions"]}')
    factory=hw_check.get('monitor') or (lambda:hw_guard.Monitor(cfg,on_emergency=emergency))
    monitor=factory().start()
    ACTIVE_GUARD['monitor']=monitor
    return monitor


def release_hw_slots(run,policy,now,reason,produced):
    """After a hardware safety stop: give this run's unfilled slots back for a limited same-day retry."""
    handled=(run.get('slots') or {}).get('handled') or []
    if not run.get('scheduled') or not handled:return ''
    try:
        cfg=ap.hw_retry_cfg(policy)
        out=[{'slot':s,**ap.release_slot_for_retry(s,now(),reason,cfg)} for s in handled[max(0,int(produced)):]]
    except Exception as exc:  # never mask the safety stop itself
        run['events'].append(f'slot yeniden deneme kaydi yazilamadi: {type(exc).__name__}: {exc}')
        return ''
    run['hardware_retry']=out
    msgs=[]
    for r in out:
        if r.get('released'):
            at=datetime.fromisoformat(r['not_before']).astimezone(ap.TSI).strftime('%H:%M')
            msgs.append(f"{r['slot']} slotu en erken {at} TSI yeniden denenecek (deneme {r['attempt']}/{r['max']}; "
                        'baslangic donanim kontrolu yine gecmeli)')
        else:
            msgs.append(f"{r['slot']} slotu yeniden denenmeyecek: {r.get('why')}")
    run['events'].extend(msgs)
    return ' | '+'; '.join(msgs) if msgs else ''


def autopilot(count=None, scheduled=False, yt=None, comfy=comfy_runtime, produce=produce_job, now=None, hw_check=None,
              online=None, startup=False):
    """Unattended PRIVATE production + upload, offline-first.
    1) queued videos are uploaded first (needs internet + verified channel); 2) new videos are produced only if the
    day's remaining upload limit is not already covered by the queue. Production needs no internet.
    Scheduled: today's due slots (10/14/18 TSI) incl. same-day missed ones; earlier days are never accumulated.
    Exit codes: 0 ok/nothing to do, 2 job failures, 3 OAuth needs the user, 4 stopped (STOP/revoked/already
    running/policy), 5 ComfyUI not ready, 6 systemic error / failed pre-check, 7 hardware (thermal) safety stop."""
    now=now or (lambda:datetime.now(timezone.utc))
    uploader=load('uploader','14_youtube_uploader.py')
    policy=uploader.load_policy()
    qcfg=ap.queue_cfg(policy)
    online=online or (lambda:ap.online(qcfg['connectivity_host'],443,float(qcfg['connectivity_timeout_seconds'])))
    from uuid import uuid4
    stamp=now().strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:12]
    run={'started_at_utc':now().isoformat(),'scheduled':scheduled,'startup':startup,'count_arg':count,'events':[],
         'jobs':[],'llm_used':False,'privacy':'private'}
    path=AUTO/'runs'/f'autopilot_{stamp}.json'
    lock=ap.RunLock(ap.LOCK)
    chan=load('existing_channel','15_youtube_channel.py')  # one module object: its AuthRequired is caught below
    comfy_info=None;code=0;monitor=None;holder={};ctx={'yt':yt};produced=0;uploaded=0
    try:
        auto=ap.authorization(policy,now())
        slots=ap.due_slots(policy,now()) if scheduled else []
        remaining,limit,done=ap.remaining_today(policy,read_index(),now())
        force_net=startup or bool(slots) or not scheduled
        if scheduled and not slots and not (remaining>0 and (upload_queue(now()) or (AUTO/'upload_pending.json').is_file()) and
                                            ap.net_check_due(ap.read_state(),now(),qcfg,force_net)):
            raise ap.AutopilotStop('Bekleyen is yok (slot yok; kuyruk bos ya da bekleme suresinde).','nothing_due')
        lock.acquire({'scheduled':scheduled,'slots':slots,'startup':startup})
        run['counter']={'day_tsi':ap.tsi_day(now()),'start':f'{done}/{limit}','limit':limit}
        run['events'].append(f'gunluk sayac baslangic (TSI {ap.tsi_day(now())}): {done}/{limit}')
        run['queue']={'start':len(pending_uploads())}
        if remaining<=0 and not slots:raise ap.AutopilotStop(f'Gunluk sinir dolu ({done}/{limit}).','daily_cap')
        # 1) ready videos first (no GPU work while uploading)
        uploaded+=upload_phase(policy,auto,qcfg,now,run,ctx,chan,online,force_net)
        # 2) production only for the part of today's limit not covered by the queue
        remaining=ap.remaining_today(policy,read_index(),now())[0]
        need=max(0,remaining-len(pending_uploads()))
        heavy=ap.heavy_busy() if need>0 else None
        if heavy:  # training / quality experiment running: no production on top of it; slots stay due (same day)
            run['events'].append(f"agir is suruyor ({heavy.get('heavy_work')}, pid {heavy.get('pid')}): uretim ertelendi, "
                                 'slotlar bir sonraki uyanmada')
            need=0;slots=[]
        if scheduled:
            want=min(len(slots),int(qcfg['max_catchup_per_run']),int(ap.schedule_cfg(policy).get('videos_per_slot',1))*len(slots))
            for slot in slots[:want]:ap.mark_slot(slot)  # marked first: a crash never re-runs this slot
            run['slots']={'due':slots,'handled':slots[:want],'left_for_next_run':slots[want:]}
            target=min(want,need)
            if want>target:run['events'].append(f'{want-target} slot kuyruk/gunluk sinirla karsilandi; yeni uretim yok')
        else:
            target=min(need,remaining if count is None else max(0,int(count)-uploaded))
        run['production']={'target':target,'need':need,'pending_queue':len(pending_uploads())}
        if target<=0 and remaining<=0 and not uploaded:
            raise ap.AutopilotStop(f'Gunluk sinir dolu ({done}/{limit}).','daily_cap')
        titles={t:b['title'] for t,b in load('script_gen','10_script_generation.py').BRIEFS.items()}
        cache=read_channel_cache()
        channel_titles=cache.get('titles') or []
        if target>0 and not ctx.get('verified'):
            run['events'].append('kanal bilgisi guncel dogrulanamadi; tekrar onleme yerel kayitlar + kanal onbellegi '
                                 f"({cache.get('fetched_at') or 'onbellek yok'}) ile")
        attempts=0;tried=set();last_signature=None
        max_attempts=target*int(auto.get('max_attempts_per_video',2))
        if target>0:
            monitor=start_production_checks(run,holder,hw_check)
        while produced<target and attempts<max_attempts:
            ap.authorization(policy,now())
            if monitor is not None:monitor.wait_until_safe()
            excluded=ap.excluded_topics(policy,read_index(),titles,channel_titles,blocked_topics()|tried)
            if not [t for t in titles if t not in excluded]:
                raise ap.AutopilotStop('Uretilecek yeni konu kalmadi (kanaldaki/uretilmis konular dislandi).','no_topic_left')
            attempts+=1
            base_id=ap.new_job_id(now(),f'v{attempts}')
            job_id=base_id
            suffix=1
            JOBS.mkdir(parents=True,exist_ok=True)
            while True:
                try:
                    (JOBS/job_id).mkdir(exist_ok=False)
                    break
                except FileExistsError:
                    job_id=f'{base_id}-{suffix:03d}'
                    suffix+=1
            job={'job_id':job_id,'created_at_utc':now().isoformat(),'status':'producing',
                 'steps':[],'excluded_topics':excluded,'privacy':'private','mode':ap.MODE,
                 'fact_check_status':'NOT_VERIFIED','public_allowed':False}
            job_write(job)
            if comfy_info is None:
                comfy_info=comfy.ensure_ready()
                holder['comfy']=comfy_info
                run['comfyui']={k:comfy_info.get(k) for k in ('action','owned','pid','models_verified',
                                                              'extra_model_paths_config','extra_model_paths_generated')}
            ok=produce(job,excluded,comfy_info['server'])
            if job.get('topic'):tried.add(job['topic'])
            if ok:
                produced+=1
                uploaded+=upload_phase(policy,auto,qcfg,now,run,ctx,chan,online,force_net)  # GPU step finished
                if job['job_id'] not in [x.get('job_id') for x in run['jobs']]:
                    run['jobs'].append({k:read(job_dir(job)/'job.json').get(k) for k in
                                        ('job_id','topic','status','upload','error','failure')})
            else:
                run['jobs'].append({k:job.get(k) for k in ('job_id','topic','status','upload','error','failure')})
            if monitor is not None and monitor.state in ('emergency','stop'):
                raise hw_guard.ThermalStop(monitor.policy.reason)
            failure=job.get('failure') if not ok else None
            if failure:
                if failure.get('category')=='systemic':
                    raise ap.AutopilotStop(f"Sistemik hata ({failure['step']}): "+'; '.join(failure['details'])[:400]
                                           +' -> yeni konu denenmedi.','systemic_error')
                if failure.get('signature')==last_signature:
                    msg=f"Ayni hata art arda tekrarlandi ({failure['signature']})"
                    if produced<target and attempts<max_attempts:
                        raise ap.AutopilotStop(msg+'; GPU suresi harcamamak icin yeni konu denenmedi.','systemic_error')
                    run['events'].append(msg)
                last_signature=failure.get('signature')
        failed=[j for j in run['jobs'] if j.get('status') in ('failed','stopped_thermal','stopped_memory','upload_blocked')]
        queued=len(pending_uploads())
        run['result']=(f'{uploaded} yuklendi, {produced} uretildi, kuyrukta {queued}'
                       +(f', {len(failed)} basarisiz is' if failed else ''))
        if failed:
            code=2;notify('uretim',run['result']+' | ayrinti: '+str(LAST_RUN))
        if ctx.get('auth_error'):
            code=3;run['result']+=' | OAuth yeniden yetki gerekli'
        if scheduled and not slots and not uploaded and not failed and not ctx.get('first_offline') \
                and not ctx.get('auth_error'):
            run['quiet']=True  # periodic offline re-check with nothing new: no report spam
    except ap.AutopilotStop as exc:
        run['result']=f'durdu: {exc}';run['stop_code']=exc.code
        code=0 if exc.code in BENIGN_STOPS else (6 if exc.code in SYSTEMIC_STOPS else (7 if exc.code in THERMAL_STOPS else 4))
        if scheduled and exc.code=='already_running':
            code=0;run['quiet']=True  # a 20-min wake during a long production: expected, not a problem
        if exc.code in ('thermal_start','memory_start'):
            run['result']+=release_hw_slots(run,policy,now,str(exc),produced)
        if code:notify('durdu',run['result'][len('durdu: '):] if exc.code in ('thermal_start','memory_start') else str(exc))
    except hw_guard.ThermalStop as exc:
        kind=hw_guard.stop_kind(str(exc))
        run['result']=f'donanim guvenligi ({"bellek" if kind=="memory" else "sicaklik"}): {exc}'
        run['stop_code']=kind;code=7
        run['result']+=release_hw_slots(run,policy,now,str(exc),produced)
        notify('bellek' if kind=='memory' else 'sicaklik',run['result'])
    except chan.AuthRequired as exc:
        run['result']=f'OAuth: {exc}';code=3;notify('oauth',str(exc))
    except comfy_runtime.ComfyUIError as exc:
        run['result']=f'ComfyUI: {exc}';code=5;notify('comfyui',str(exc))
    except Exception as exc:
        run['result']=f'hata: {type(exc).__name__}: {str(exc)[:400]}';code=2;notify('hata',run['result'])
    finally:
        if monitor is not None:
            monitor.stop();ACTIVE_GUARD['monitor']=None
            run['hardware']=monitor.summary()
            try:run['hardware']['timeline_csv']=str(monitor.write_timeline(path.with_name(path.stem+'_hw.csv')))
            except OSError as exc:run['hardware']['timeline_csv']=f'yazilamadi: {type(exc).__name__}'
            run['hardware']['cpu_temperature']=holder.get('cpu_temperature')
        if comfy_info:
            try:run['comfyui_shutdown']=comfy.shutdown(comfy_info, cleanup_failed=True) if code != 0 else comfy.shutdown(comfy_info)
            except Exception as exc:run['comfyui_shutdown']=f'hata: {type(exc).__name__}'
        if 'counter' in run:
            try:
                _,limit_end,done_end=ap.remaining_today(policy,read_index(),now())
                run['counter']['end']=f'{done_end}/{limit_end}'
                run['counter']['produced_this_run']=produced
                run['counter']['uploaded_this_run']=uploaded
                run['queue']['end']=len(pending_uploads())
                run['events'].append(f"gunluk sayac bitis (TSI {run['counter']['day_tsi']}): {done_end}/{limit_end} | "
                                     f"bu calisma: {produced} uretim, {uploaded} yukleme | kuyruk {run['queue']['start']}"
                                     f" -> {run['queue']['end']}")
            except Exception as exc:  # noqa: BLE001 - reporting only
                run['counter']['end']=f'okunamadi: {type(exc).__name__}'
        lock.release()
        run['exit_code']=code
        quiet=run.get('quiet') or (scheduled and run.get('stop_code') in QUIET_STOPS)
        _write_check(run)  # every wake: scheduler check line (never overwrites the production report)
        if not quiet and 'counter' in run:
            _write_run(run,path);print('Calisma kaydi:',path)
        elif not quiet:  # refused before doing any work (lock, STOP, window...): own record, LAST_RUN kept
            write(path.with_name('check_'+path.name),run)
        print('Sonuc:',run.get('result'))
    return code


def hw_status():
    cfg=hw_guard.load_config();limits=hw_guard.manufacturer_limits()
    thr=hw_guard.effective_thresholds(cfg,limits);sample=hw_guard.query_gpu()
    print('GPU anlik:',json.dumps(sample,ensure_ascii=False) if sample else 'OKUNAMADI (nvidia-smi)')
    print('Uretici sinirlari (nvidia-smi):',json.dumps(limits,ensure_ascii=False))
    print('Etkin esikler (C): uyari',thr['warn_c'],'| duraklat',thr['pause_c'],f"({thr['pause_sustain_seconds']:.0f} sn)",
          '| acil',thr['emergency_c'],'| devam <=',thr['resume_below_c'],f"({thr['cooldown_min_seconds']:.0f} sn)",
          '| baslatma <=',thr['start_max_c'])
    print('RAM:',hw_guard.ram_status() or 'OKUNAMADI')
    print('CPU sicakligi:',json.dumps(hw_guard.cpu_temperature(cfg),ensure_ascii=False))
    print('Monitor durumu:',json.dumps(hw_guard.read_state(),ensure_ascii=False) or 'yok')


def autonomy_status():
    policy=load('uploader','14_youtube_uploader.py').load_policy()
    auto=policy.get('autonomous_private_upload',{})
    state=ap.read_state();now=datetime.now(timezone.utc)
    try:
        ap.authorization(policy,now);auth='YETKILI'
    except ap.AutopilotStop as exc:auth='YETKISIZ: '+str(exc)
    remaining,limit,done=ap.remaining_today(policy,read_index(),now)
    sched=ap.schedule_cfg(policy)
    print('Otomatik private yukleme:',auth)
    print('Pencere:',auto.get('window_start'),'->',auto.get('window_end'),'| kanal:',auto.get('expected_channel_id'))
    print(f'Bugun (TSI {ap.tsi_day(now)}): {done}/{limit} yuklendi, kalan {remaining}')
    print('Gunluk sinirlar:',{**(auto.get('daily_limits') or {}).get('by_date_tsi',{}),**(state.get('day_limits') or {})})
    print('Zamanlama:', 'ACIK' if sched.get('enabled') else 'KAPALI', sched.get('hours_tsi'), 'slot basina',sched.get('videos_per_slot'))
    print('STOP dosyasi:','VAR' if ap.STOP.exists() else 'yok','| kilit:','VAR' if ap.LOCK.exists() else 'yok')
    try:due=ap.due_slots(policy,now,state)
    except ap.AutopilotStop:due=[]
    print('Bugun bekleyen slot:',due or 'yok','| yapilan:',[x for x in state.get('slots_done') or [] if x.startswith(ap.tsi_day(now))])
    net=state.get('net') or {}
    print('Baglanti:',('bilinmiyor' if not net else ('VAR' if net.get('online') else 'YOK (son kontrol '+str(net.get('last_check_at'))
          +', sonraki '+str(net.get('next_check_at'))+', kesinti basi '+str(net.get('offline_since'))+')')))
    q=upload_queue();print(f'Yukleme kuyrugu: {len(q)} video'+(' | '+', '.join(f"{j['job_id']}({j.get('topic')})" for j in q) if q else ''))
    if (AUTO/'upload_pending.json').is_file():print('DIKKAT: sonucu belirsiz yukleme var; kanal dogrulandiginda uzlastirilir.')
    if PROGRESS.is_file():
        pr=read(PROGRESS);alive=bool(pr.get('pid')) and ap.pid_alive(pr['pid'])
        if pr.get('state')=='producing' and alive:
            st=ap.parse_time(pr.get('step_started_at'));el=(now-st).total_seconds() if st else 0.0
            names=pr.get('steps') or [];i=max(0,int(pr.get('step_index') or 1)-1)
            eta=eta_seconds(names,i,el,pr.get('history_seconds') or {}) if names else None
            print(f"AKTIF URETIM: is {pr.get('job_id')} | konu {pr.get('topic')} | adim {pr.get('step')} "
                  f"({pr.get('step_index')}/{pr.get('steps_total')}, {el/60:.1f} dk)"+(f" | sahne {pr['scene']}" if pr.get('scene') else '')
                  +(f" | tahmini kalan ~{eta/60:.0f} dk (gecmis medyan sureler)" if eta is not None else ' | kalan sure: gecmis olcum yok'))
            if pr.get('scene_line'):print('  son sahne satiri:',pr['scene_line'])
        else:
            print('Aktif uretim yok. Son durum:',pr.get('state'),pr.get('job_id'),pr.get('updated_at'))
    if (AUTO/'SCHEDULER_CHECK.txt').is_file():
        print('Son zamanlayici kontrolleri:');print('\n'.join((AUTO/'SCHEDULER_CHECK.txt').read_text(encoding='utf-8').splitlines()[-3:]))
    jobs=list_jobs()
    print('Isler:',{s:sum(1 for j in jobs if j.get('status')==s) for s in sorted({j.get('status') for j in jobs})})
    if LAST_RUN.is_file():print(LAST_RUN.read_text(encoding='utf-8'))


def autonomy_stop():
    AUTO.mkdir(parents=True,exist_ok=True)
    ap.STOP.write_text('Acil durdurma: '+datetime.now(timezone.utc).isoformat()+'\n',encoding='utf-8')
    print('STOP olusturuldu: calisan uretim bir sonraki adim oncesinde durur, yeni yukleme baslamaz.')


def autonomy_resume():
    if not ap.STOP.exists():print('STOP dosyasi yok.');return
    ap.STOP.rename(AUTO/('STOP_cleared_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
    print('STOP kaldirildi (dosya STOP_cleared_* olarak saklandi). Geri alinmis yetki varsa o ayrica gecerlidir.')


def autonomy_revoke():
    state=ap.read_state()
    state.update(revoked=True,revoked_at=datetime.now(timezone.utc).isoformat())
    ap.write_state(state);autonomy_stop()
    print('Otomatik yukleme yetkisi GERI ALINDI. Zamanlanmis gorevi kapatmak icin:\n'
          '  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\\register_autopilot_task.ps1 -Disable\n'
          'Google hesabindaki OAuth erisimini tamamen kaldirmak icin: https://myaccount.google.com/permissions')


def autonomy_reauthorize(ask=input):
    if ask('Otomatik PRIVATE yukleme yetkisini yeniden vermek icin `YETKI VER` yazin: ').strip()!='YETKI VER':
        raise RuntimeError('Yetki yeniden verilmedi.')
    state=ap.read_state();state.update(revoked=False,reauthorized_at=datetime.now(timezone.utc).isoformat())
    ap.write_state(state);print('Geri alma kaldirildi. STOP varsa `autonomy-resume` gerekir; pencere ve sinirlar politikadan gelir.')


def autonomy_limit(date, count):
    policy=load('uploader','14_youtube_uploader.py').load_policy()
    hard=int(((policy.get('autonomous_private_upload') or {}).get('daily_limits') or {}).get('hard_max_per_day',3))
    datetime.strptime(date,'%Y-%m-%d')
    if not 0<=count<=hard:raise ValueError(f'Gunluk sinir 0..{hard} olmali.')
    state=ap.read_state();state.setdefault('day_limits',{})[date]=count;ap.write_state(state)
    print(f'{date} TSI icin gunluk sinir {count} (yetki penceresi disindaki gunlerde etkisiz).')


def autonomy_schedule(hours=None, per_slot=None, enable=None):
    state=ap.read_state();sched=dict(state.get('schedule') or {})
    if hours is not None:
        parsed=[h.strip() for h in hours.split(',') if h.strip()]
        import re
        if not all(re.fullmatch(r'([01]\d|2[0-3]):[0-5]\d',h) for h in parsed):raise ValueError('Saat bicimi HH:MM,HH:MM')
        sched['hours_tsi']=parsed
    if per_slot is not None:
        if not 1<=per_slot<=3:raise ValueError('slot basina 1..3 video')
        sched['videos_per_slot']=per_slot
    if enable is not None:sched['enabled']=enable
    state['schedule']=sched;ap.write_state(state)
    print('Zamanlama:',ap.schedule_cfg(load('uploader','14_youtube_uploader.py').load_policy()))


def run_all(topic=None, live=False, server='http://127.0.0.1:8188', upload=False, learned_experimental=False):
    """One autonomous chain: decision -> script/voice -> plan -> images -> clips+QA -> compose -> gate -> (upload).
    Stops at the first failed step; every run is logged with measured step durations."""
    import time
    server=require_local_url(server,'ComfyUI')
    log={'started_at_utc':datetime.now(timezone.utc).isoformat(),'topic_arg':topic,'learned_experimental':learned_experimental,'steps':[]}
    from uuid import uuid4
    path=AUTO/'runs'/('run_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:12]+'.json')
    steps=[('prepare',lambda:prepare(live,topic,None,learned_experimental)),
           ('images',lambda:runpy('13_visual_asset_generator.py','--server',server)),
           ('clips',lambda:runpy('25_scene_qa.py','--server',server)),
           ('compose',lambda:runpy('18_motion_assembler.py')),
           ('upload_gate',check_video)]
    if upload:steps.append(('upload',autonomous_upload))
    try:
        for name,fn in steps:
            t=time.time()
            try:
                result=fn()
            except (Exception,SystemExit) as exc:
                log['steps'].append({'step':name,'status':'failed','seconds':round(time.time()-t,2),
                                     'error':f'{type(exc).__name__}: {str(exc)[:300]}'})
                raise RuntimeError(f'Otonom akis {name} adiminda durdu: {exc}') from None
            log['steps'].append({'step':name,'status':result if isinstance(result,str) else 'ok','seconds':round(time.time()-t,2)})
        if not upload:log['steps'].append({'step':'upload','status':'skipped_not_requested'})
    finally:
        log['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        write(path,log)
        print('Calisma kaydi:',path)


def visual_preview(profile):
    """Compose the CURRENT production clips + voice with another visual profile into outputs/quality_lab/
    (production video/report untouched, preview_only=true, never uploadable)."""
    out=ROOT/'outputs'/'quality_lab'/f"preview_{profile}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    runpy('18_motion_assembler.py','--profile',profile,'--preview-dir',out)
    print('Onizleme:',out/'preview.mp4','| uretim videosu degismedi, yuklenemez.')
    return out


def visual_profile_cmd(activate=None, confirm=False):
    import visual_profile as vp
    cfg=read(vp.CONFIG)
    for name,prof in cfg['profiles'].items():
        print(('* ' if name==cfg['active'] else '  ')+name,'|',prof.get('status'))
    if not activate:return
    if activate not in cfg['profiles']:raise ValueError(f'Bilinmeyen profil: {activate}')
    previews=[p for p in (ROOT/'outputs'/'quality_lab').glob('preview_*/preview_report.json')
              if read(p).get('visual_profile')==activate] if (ROOT/'outputs'/'quality_lab').is_dir() else []
    if not previews:raise RuntimeError(f'{activate} icin onizleme yok; once `visual-preview --profile {activate}` ve izleme.')
    if not confirm:raise RuntimeError('Etkinlestirmek icin --confirm (onizlemeyi izlediginizi onaylar).')
    backup=vp.CONFIG.with_name('visual_profiles_before_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    shutil.copy2(vp.CONFIG,backup)
    cfg['active']=activate
    cfg['activated_at_utc']=datetime.now(timezone.utc).isoformat()
    write(vp.CONFIG,cfg)
    print('Aktif gorsel profil:',activate,'| yedek:',backup.name,'| prosedurel klipler yeni profille yeniden uretilecek.')


def select_video(video, script):
    global VIDEO, DRAFT, REPORT, APPROVAL
    VIDEO = video.resolve()
    DRAFT = script.resolve()
    if {'quality_lab','voice_compare'} & set(VIDEO.parts):
        raise ValueError('Deney/onizleme ciktilari yuklenemez (quality_lab / voice_compare).')
    if VIDEO.suffix.lower() != '.mp4' or DRAFT.suffix.lower() != '.json':
        raise ValueError('--video bir MP4, --script bir JSON dosyasi olmali.')
    # A video chosen by path still needs its own QA report: <video>.qa.json next to it,
    # or the default compose report. check_video() verifies the report's video SHA256.
    sidecar = VIDEO.with_suffix('.qa.json')
    REPORT = sidecar if sidecar.is_file() else DEFAULT_REPORT
    key = hashlib.sha256(json.dumps([str(VIDEO), str(DRAFT)]).encode()).hexdigest()
    APPROVAL = AUTO / f'approval_{key}.json'


def select_latest_video():
    render_dir = ROOT / 'outputs' / 'video_render'
    videos = [path for path in render_dir.glob('*.mp4') if path.is_file()]
    if not videos:
        raise RuntimeError(f'MP4 bulunamadi: {render_dir}')
    video = max(videos, key=lambda path: (path.stat().st_mtime_ns, path.name))
    print('Bulunan son MP4:', video, flush=True)
    if video != VIDEO:
        script = video.with_suffix('.json')
        if not script.is_file():
            raise RuntimeError(f'Bu videonun baslik/aciklama dosyasi eksik: {script}')
        select_video(video, script)


def main():
    p=argparse.ArgumentParser(description='YouTube Shorts veri -> AI video -> insan QA -> private upload v5')
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('status')
    research=sub.add_parser('research');research.add_argument('--live',action='store_true')
    prepare_parser=sub.add_parser('prepare');prepare_parser.add_argument('--live',action='store_true')
    prepare_parser.add_argument('--topic',default=None,help='Bos birakilirsa konu strateji motorundan gelir.')
    sub.add_parser('replan',help='Yalniz gorsel plani guncelle: ses izi/altyazi korunur, eski plan arsivlenir')
    images=sub.add_parser('images');images.add_argument('--workflow',required=True,type=Path)
    images.add_argument('--server',default='http://127.0.0.1:8188')
    motion=sub.add_parser('motion');motion.add_argument('--workflow',required=True,type=Path)
    motion.add_argument('--server',default='http://127.0.0.1:8188')
    clips=sub.add_parser('clips',help='Moduler motorla sahne klipleri + sahne QA + yalniz hatali sahneyi yeniden uretme')
    clips.add_argument('--engine',default=None);clips.add_argument('--server',default='http://127.0.0.1:8188')
    clips.add_argument('--check-only',action='store_true')
    clips.add_argument('--scene',type=int,action='append')
    compose=sub.add_parser('compose');compose.add_argument('--allow-loop-preview',action='store_true')
    compose.add_argument('--skip-scene-qa',action='store_true',help='Yuklenemez onizleme')
    check=sub.add_parser('review');check.add_argument('--channel-id',required=True)
    upload=sub.add_parser('upload-private');upload.add_argument('--confirm-upload',action='store_true')
    upload.add_argument('--integration-test',action='store_true',help='Kayitli private entegrasyon testi (politikada sinirli)')
    upload.add_argument('--channel-id',default=None,help='Entegrasyon testinde beklenen kanal (UC...)')
    upload.add_argument('--allow-duplicate-title',action='store_true')
    sub.add_parser('upload-check',help='Yukleme oncesi salt okunur hazirlik kontrolu (API cagrisi yok)')
    sub.add_parser('upload-reconcile',help='Kesilen yuklemeyi yeniden yuklemeden kanalda ara ve kaydet')
    runp=sub.add_parser('run',help='Otonom akis: karar -> uretim -> QA -> montaj -> kapi (-> yukleme politikaya bagli)')
    runp.add_argument('--topic',default=None);runp.add_argument('--live',action='store_true')
    runp.add_argument('--server',default='http://127.0.0.1:8188');runp.add_argument('--upload',action='store_true')
    runp.add_argument('--learned-experimental',action='store_true',help='TEK deneysel calisma: icerigi ogrenen model secer (otopilot degismez)')
    apl=sub.add_parser('autopilot',help='Gozetimsiz PRIVATE uretim+yukleme (yetki penceresi, gunluk sinir, kilit)')
    apl.add_argument('--count',type=int,default=None,help='Bu calismada en fazla video (gunluk kalan ile sinirli)')
    apl.add_argument('--scheduled',action='store_true',help='Zamanlayicidan: bugunun gelmis slotlari + kuyruk')
    apl.add_argument('--startup',action='store_true',help='Windows oturum acilisi: baglantiyi 20 dk beklemeden kontrol et')
    smk=sub.add_parser('smoke-test',help='Yuklemesiz: ComfyUI oto-baslatma, model erisimi, aktif termal izleme, guvenli kapanis')
    smk.add_argument('--no-generate',action='store_true',help='Gorsel uretme; ComfyUI acikken yalniz izleme yap')
    smk.add_argument('--seconds',type=int,default=30,help='--no-generate ile izleme suresi (sn)')
    sub.add_parser('autonomy-status');sub.add_parser('autonomy-stop');sub.add_parser('autonomy-resume')
    sub.add_parser('autonomy-revoke');sub.add_parser('autonomy-reauthorize')
    lim=sub.add_parser('autonomy-limit');lim.add_argument('--date',required=True);lim.add_argument('--count',type=int,required=True)
    sch=sub.add_parser('autonomy-schedule');sch.add_argument('--hours',default=None);sch.add_argument('--per-slot',type=int,default=None)
    g=sch.add_mutually_exclusive_group();g.add_argument('--enable',dest='enable',action='store_true',default=None)
    g.add_argument('--disable',dest='enable',action='store_false')
    sub.add_parser('comfyui-check',help='ComfyUI baglanti/baslatma yolu kontrolu (hicbir sey baslatmaz)')
    sub.add_parser('preflight',help='Uretim oncesi bagimlilik kontrolu (Whisper/Kokoro/FFmpeg/paketler/disk); salt okunur')
    sub.add_parser('hw-status',help='GPU sicaklik/VRAM/guc + uretici sinirlari + etkin esikler (yalniz okur)')
    vpp=sub.add_parser('visual-preview',help='Mevcut klipleri baska gorsel profille onizle (quality_lab, yuklenmez)')
    vpp.add_argument('--profile',required=True)
    vpc=sub.add_parser('visual-profile',help='Gorsel profilleri listele / onizlemesi izlenmis profili etkinlestir')
    vpc.add_argument('--activate',default=None);vpc.add_argument('--confirm',action='store_true')
    sub.add_parser('youtube-auth');sub.add_parser('snapshot')
    publish=sub.add_parser('publish-public');publish.add_argument('--confirm-public',action='store_true')
    for command in (check, upload, publish):
        selection = command.add_mutually_exclusive_group()
        selection.add_argument('--latest', action='store_true')
        selection.add_argument('--video', type=Path)
        command.add_argument('--script', type=Path)
    args=p.parse_args()
    try:
        if args.command in ('review', 'upload-private', 'publish-public'):
            if bool(args.video) != bool(args.script):
                p.error('--video ve --script birlikte verilmeli.')
            if args.latest:
                select_latest_video()
            elif args.video:
                select_video(args.video, args.script)
        if args.command=='status':status()
        elif args.command=='research':load('research','16_live_youtube_research.py').research(args.live)
        elif args.command=='prepare':prepare(args.live,args.topic)
        elif args.command=='replan':replan()
        elif args.command=='images':
            runpy('13_visual_asset_generator.py','--workflow',args.workflow,'--server',require_local_url(args.server,'ComfyUI'))
        elif args.command=='motion':
            runpy('17_comfy_motion_batch.py','--workflow',args.workflow,'--server',require_local_url(args.server,'ComfyUI'))
        elif args.command=='clips':
            runpy('25_scene_qa.py',*(['--engine',args.engine] if args.engine else []),
                  *[x for n in (args.scene or []) for x in ('--scene',n)],
                  *(['--check-only'] if args.check_only else ['--server',require_local_url(args.server,'ComfyUI')]))
        elif args.command=='compose':
            runpy('18_motion_assembler.py',*(['--allow-loop-preview'] if args.allow_loop_preview else []),
                  *(['--skip-scene-qa'] if args.skip_scene_qa else []))
        elif args.command=='review':approve(args.channel_id)
        elif args.command=='upload-private':
            upload_private(args.confirm_upload,args.integration_test,args.channel_id,args.allow_duplicate_title)
        elif args.command=='upload-reconcile':upload_reconcile()
        elif args.command=='upload-check':upload_check()
        elif args.command=='run':run_all(args.topic,args.live,args.server,args.upload,args.learned_experimental)
        elif args.command=='autopilot':raise SystemExit(autopilot(args.count,args.scheduled,startup=args.startup))
        elif args.command=='smoke-test':
            raise SystemExit(load('smoke','smoke_test.py').run(not args.no_generate,args.seconds))
        elif args.command=='autonomy-status':autonomy_status()
        elif args.command=='autonomy-stop':autonomy_stop()
        elif args.command=='autonomy-resume':autonomy_resume()
        elif args.command=='autonomy-revoke':autonomy_revoke()
        elif args.command=='autonomy-reauthorize':autonomy_reauthorize()
        elif args.command=='autonomy-limit':autonomy_limit(args.date,args.count)
        elif args.command=='autonomy-schedule':autonomy_schedule(args.hours,args.per_slot,args.enable)
        elif args.command=='comfyui-check':comfy_runtime.check()
        elif args.command=='preflight':
            report=load('preflight','preflight.py').run_all()
            for r in report['checks']:print(('TAMAM ' if r['ok'] else 'HATA  ')+r['name']+': '+str(r['detail']))
            print('ON KONTROL:','GECTI' if report['ok'] else 'BASARISIZ');raise SystemExit(0 if report['ok'] else 1)
        elif args.command=='hw-status':hw_status()
        elif args.command=='visual-preview':visual_preview(args.profile)
        elif args.command=='visual-profile':visual_profile_cmd(args.activate,args.confirm)
        elif args.command=='youtube-auth':runpy('15_youtube_channel.py','auth')
        elif args.command=='snapshot':runpy('15_youtube_channel.py','snapshot')
        elif args.command=='publish-public':
            if not args.confirm_public:raise RuntimeError('--confirm-public gerekli.')
            approval = verify_approved()
            load('publish', '19_publish_approved.py').publish(approval=approval)
    except (RuntimeError,ValueError,subprocess.CalledProcessError,FileNotFoundError) as e:
        print('HATA:',e,file=sys.stderr)
        raise SystemExit(2)

if __name__=='__main__': main()
