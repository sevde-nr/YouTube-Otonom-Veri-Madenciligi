"""Explicitly publish an approved PRIVATE video to PUBLIC on the exact reviewed channel.
The real authorization requires youtube.force-ssl, stored in a separate local token.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import oauth_store  # noqa: E402
POLICY=ROOT/'config'/'upload_policy.json'
AUTO=ROOT/'outputs'/'automation'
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
    c=None
    stored=oauth_store.load(TOKEN)
    if stored:
        c=Credentials.from_authorized_user_info(json.loads(stored),SCOPES)
        if not c.has_scopes(SCOPES):c=None
    if c and c.expired and c.refresh_token:c.refresh(Request())
    if not c or not c.valid:
        flow=InstalledAppFlow.from_client_secrets_file(str(CLIENT),SCOPES)
        c=flow.run_local_server(host='127.0.0.1',port=0,access_type='offline',prompt='consent')
    oauth_store.save(TOKEN,c.to_json())
    return c


def public_allowed(record, policy=None):
    """Public is a separate, explicitly enabled step; integration-test uploads can never become public."""
    policy = policy if policy is not None else (json.loads(POLICY.read_text(encoding='utf-8')) if POLICY.is_file() else {})
    pub = policy.get('public_publish', {})
    if not pub.get('enabled'):
        raise RuntimeError('Public yayin politikada kapali (config/upload_policy.json public_publish.enabled=false).')
    if record.get('mode') == 'private_integration_test' and not pub.get('allow_integration_test_uploads', False):
        raise RuntimeError('Entegrasyon testi yuklemesi public yapilamaz.')
    if pub.get('requires_fact_check_verified', True) and record.get('fact_check_status') != 'VERIFIED':
        raise RuntimeError('Kaynak dogrulamasi VERIFIED olmayan icerik public yapilamaz.')
    return True


def publish(approval, yt=None):
    if approval.get('approved_for') != 'PRIVATE_UPLOAD_ONLY' or not INDEX.is_file():
        raise RuntimeError('Gecerli onay ve private yukleme kaydi gerekli.')
    digest = approval['video_sha256']
    index=json.loads(INDEX.read_text(encoding='utf-8'))
    if digest not in index:raise RuntimeError('Onaylanan videonun private yukleme kaydi yok.')
    record=index[digest]; video_id=record['video_id']
    public_allowed(record)
    if yt is None:
        from googleapiclient.discovery import build
        yt = build('youtube','v3',credentials=credentials(),cache_discovery=False)
    channels=yt.channels().list(part='snippet',mine=True).execute(num_retries=3).get('items',[])
    if len(channels) != 1:raise RuntimeError('OAuth kanali bulunamadi.')
    actual_channel_id=channels[0]['id']
    expected=approval['expected_channel_id']
    if actual_channel_id!=expected or record['channel_id']!=expected:
        raise RuntimeError('Yayin kanali onaylanan kanaldan farkli! Islem yapilmadi.')
    videos=yt.videos().list(part='snippet,status,processingDetails',id=video_id).execute(num_retries=3).get('items',[])
    if len(videos)!=1:raise RuntimeError('Gizli video YouTube tarafinda bulunamadi.')
    vid=videos[0]
    if vid.get('snippet',{}).get('channelId')!=expected:
        raise RuntimeError('Video farkli kanala ait.')
    current=vid.get('status',{}).get('privacyStatus')
    if current=='public':
        return record_public(index, record, yt, expected, video_id)
    if current!='private':raise RuntimeError('Sadece private videolar yayinlanabilir; durum='+str(current))
    processing=vid.get('processingDetails',{}).get('processingStatus','')
    if processing!='succeeded':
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
    from auto_shorts import load

    uploader = load('publish_log', '14_youtube_uploader.py')
    try:
        result = yt.videos().update(part='status', body={'id': video_id, 'status': new_status}).execute()
        if result.get('status', {}).get('privacyStatus') != 'public':
            raise RuntimeError('YouTube API public yayini dogrulamadi.')
    except Exception as exc:
        uploader.log('publish_unconfirmed', video_id=video_id, error_type=type(exc).__name__,
                     http_status=getattr(getattr(exc, 'resp', None), 'status', None))
        raise RuntimeError('Public yayin dogrulanamadi. YouTube Studio ve logu kontrol edin.') from exc
    return record_public(index, record, yt, expected, video_id)


def record_public(index, record, yt, channel_id, video_id):
    from auto_shorts import load

    uploader = load('publish_log', '14_youtube_uploader.py')
    record['privacy'] = 'public'
    uploader.write_json(INDEX, index)
    uploader.log('public_confirmed', video_id=video_id, channel_id=channel_id)
    print('PUBLIC: https://www.youtube.com/watch?v=' + video_id)
    try:
        load('publish_stats', '15_youtube_channel.py').snapshot_ids(yt, channel_id, [video_id])
    except Exception as exc:
        uploader.log('snapshot_failed_after_publish', error_type=type(exc).__name__)
        print('Public durumu dogrulandi. Snapshot komutunu tekrar deneyin.')
    return record

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--confirm-public',action='store_true')
    args=p.parse_args()
    if not args.confirm_public:raise SystemExit('--confirm-public olmadan bu komut calismaz.')
    sys.path.insert(0, str(ROOT))
    from auto_shorts import verify_approved
    publish(verify_approved())
