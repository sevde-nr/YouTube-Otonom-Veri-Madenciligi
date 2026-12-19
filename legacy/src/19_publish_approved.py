"""Explicitly publish an approved PRIVATE video to PUBLIC on the exact reviewed channel.
The real authorization requires youtube.force-ssl, stored in a separate local token.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
AUTO=ROOT/'outputs'/'automation'
APPROVAL=AUTO/'approval.json'
INDEX=AUTO/'uploads_index.json'
VIDEO=ROOT/'outputs'/'video_render'/'shorts_draft.mp4'
CLIENT=ROOT/'secrets'/'youtube_oauth_client.json'
TOKEN=ROOT/'secrets'/'youtube_publish_token.json'
SCOPES=['https://www.googleapis.com/auth/youtube.force-ssl',
        'https://www.googleapis.com/auth/youtube.readonly']


def credentials():
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    if not CLIENT.is_file():raise RuntimeError('OAuth client secrets dosyasi bulunamadi.')
    TOKEN.parent.mkdir(exist_ok=True,parents=True)
    c=None
    if TOKEN.exists():
        c=Credentials.from_authorized_user_file(str(TOKEN),SCOPES)
        if not c.has_scopes(SCOPES):c=None
    if c and c.expired and c.refresh_token:c.refresh(Request())
    if not c or not c.valid:
        flow=InstalledAppFlow.from_client_secrets_file(str(CLIENT),SCOPES)
        c=flow.run_local_server(port=0,access_type='offline',prompt='consent')
    TOKEN.write_text(c.to_json(),encoding='utf-8')
    return c


def publish():
    from googleapiclient.discovery import build
    if not (APPROVAL.exists() and INDEX.exists() and VIDEO.exists()):
        raise RuntimeError('Onay, yukleme indeksi veya MP4 eksik. Public yayin engellendi.')
    approval=json.loads(APPROVAL.read_text(encoding='utf-8'))
    digest=hashlib.sha256(VIDEO.read_bytes()).hexdigest()
    if digest!=approval['video_sha256']:
        raise RuntimeError('Onaylanan video degisti. Public yayin durduruldu.')
    index=json.loads(INDEX.read_text(encoding='utf-8'))
    if digest not in index:raise RuntimeError('Onaylanan videonun private yukleme kaydi yok.')
    record=index[digest]; video_id=record['video_id']
    yt=build('youtube','v3',credentials=credentials(),cache_discovery=False)
    channels=yt.channels().list(part='snippet',mine=True).execute().get('items',[])
    if not channels:raise RuntimeError('OAuth kanali bulunamadi.')
    actual_channel_id=channels[0]['id']
    expected=approval['expected_channel_id']
    if actual_channel_id!=expected or record['channel_id']!=expected:
        raise RuntimeError('Yayin kanali onaylanan kanaldan farkli! Islem yapilmadi.')
    videos=yt.videos().list(part='snippet,status,processingDetails',id=video_id).execute().get('items',[])
    if len(videos)!=1:raise RuntimeError('Gizli video YouTube tarafinda bulunamadi.')
    vid=videos[0]
    if vid.get('snippet',{}).get('channelId')!=expected:
        raise RuntimeError('Video farkli kanala ait.')
    current=vid.get('status',{}).get('privacyStatus')
    if current=='public':
        print('Video zaten PUBLIC. Tekrardan islem yapilmadi.');return
    if current!='private':raise RuntimeError('Sadece private videolar yayinlanabilir; durum='+str(current))
    processing=vid.get('processingDetails',{}).get('processingStatus','')
    if processing and processing!='succeeded':
        raise RuntimeError('YouTube isleme durumu basarili degil: '+processing)
    status=vid.get('status',{})
    if status.get('selfDeclaredMadeForKids') is not False:
        raise RuntimeError('Made for Kids ayari manuel kontrol edilmeli. Islem durduruldu.')
    print('Yayin kanali:',channels[0]['snippet']['title'],actual_channel_id)
    print('Video:',vid['snippet'].get('title',''), 'https://youtube.com/watch?v='+video_id)
    print('Bu islem videoyu HERKESE ACIK hale getirir!')
    if input('Devam icin tam olarak PUBLIC '+video_id+' yaz: ').strip()!='PUBLIC '+video_id:
        raise RuntimeError('Acik yayin onayi verilmedi.')
    fields=('embeddable','license','publicStatsViewable','selfDeclaredMadeForKids','containsSyntheticMedia')
    new_status={key:status[key] for key in fields if key in status}
    new_status['privacyStatus']='public'
    # Current project's realistic-looking generated satellite imagery is explicitly marked as synthetic.
    new_status['containsSyntheticMedia']=True
    result=yt.videos().update(part='status',body={'id':video_id,'status':new_status}).execute()
    if result.get('status',{}).get('privacyStatus')!='public':
        raise RuntimeError('YouTube API public yayini dogrulamadi.')
    record['privacy']='public'
    INDEX.write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PUBLIC YAYINLANDI: https://www.youtube.com/watch?v='+video_id)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--confirm-public',action='store_true')
    args=p.parse_args()
    if not args.confirm_public:raise SystemExit('--confirm-public olmadan bu komut calismaz.')
    publish()
