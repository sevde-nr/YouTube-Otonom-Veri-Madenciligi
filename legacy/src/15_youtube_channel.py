"""OAuth and read-only channel inspection. Does not upload or publish anything."""
from __future__ import annotations
import argparse, csv, json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / 'secrets' / 'youtube_oauth_client.json'
TOKEN = ROOT / 'secrets' / 'youtube_oauth_token.json'
SCOPES = [
    'https://www.googleapis.com/auth/youtube.upload',
    'https://www.googleapis.com/auth/youtube.readonly',
]

def authorize():
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
    except ImportError as exc:
        raise SystemExit('Eksik paket: python -m pip install -r requirements.txt') from exc
    if not CLIENT.is_file():
        raise SystemExit('OAuth JSON eksik: ' + str(CLIENT) + '\nGoogle Cloud > OAuth clients > Desktop app JSON dosyasini buraya yerlestirin.')
    TOKEN.parent.mkdir(parents=True, exist_ok=True)
    creds = None
    if TOKEN.exists():
        try:
            creds = Credentials.from_authorized_user_file(str(TOKEN), SCOPES)
            if not creds.has_scopes(SCOPES):
                creds = None
        except (ValueError, KeyError):
            creds = None
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    if not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT), SCOPES)
        creds = flow.run_local_server(port=0, access_type='offline', prompt='consent')
    TOKEN.write_text(creds.to_json(), encoding='utf-8')
    return creds

def service():
    from googleapiclient.discovery import build
    return build('youtube', 'v3', credentials=authorize(), cache_discovery=False)

def get_channel(yt):
    data = yt.channels().list(part='snippet,contentDetails', mine=True).execute()
    items = data.get('items', [])
    if not items:
        raise SystemExit('Bu Google hesabi icin YouTube kanali bulunamadi. Dogru kanal/Brand Account secildigini kontrol edin.')
    channel = items[0]
    return channel['id'], channel['snippet']['title'], channel['contentDetails']['relatedPlaylists']['uploads']

def snapshots(yt, uploads_playlist, count):
    ids = []
    token = None
    while len(ids) < count:
        request = yt.playlistItems().list(part='contentDetails', playlistId=uploads_playlist, maxResults=min(50,count-len(ids)), pageToken=token)
        result = request.execute()
        ids.extend(item['contentDetails']['videoId'] for item in result.get('items', []))
        token = result.get('nextPageToken')
        if not token:break
    rows = []
    for i in range(0,len(ids),50):
        response = yt.videos().list(part='snippet,statistics,status',id=','.join(ids[i:i+50])).execute()
        for v in response.get('items',[]):
            stat=v.get('statistics',{})
            rows.append({
                'snapshot_at_utc':datetime.now(timezone.utc).isoformat(),
                'video_id':v['id'],
                'title':v.get('snippet',{}).get('title',''),
                'published_at':v.get('snippet',{}).get('publishedAt',''),
                'privacy':v.get('status',{}).get('privacyStatus',''),
                'view_count':stat.get('viewCount',''),
                'like_count':stat.get('likeCount',''),
                'comment_count':stat.get('commentCount',''),
            })
    out=ROOT/'outputs'/'youtube_own_snapshots'/'channel_snapshots.csv'
    out.parent.mkdir(parents=True,exist_ok=True)
    fields=['snapshot_at_utc','video_id','title','published_at','privacy','view_count','like_count','comment_count']
    with out.open('a',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        if f.tell()==0:writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} video olcumu kaydedildi: {out}')
    print('Not: Bu dosya sadece kendi kanaliniza ait snapshot kayitlarini icerir; yeniden egitim henüz otomatik degildir.')

def main():
    parser=argparse.ArgumentParser(description='YouTube OAuth kimlik dogrulama / kanal snapshot')
    parser.add_argument('action',choices=['auth','snapshot'])
    parser.add_argument('--max-videos',type=int,default=50)
    args=parser.parse_args()
    if args.max_videos<1 or args.max_videos>500:
        parser.error('--max-videos 1 ile 500 arasinda olmali')
    yt=service()
    channel_id,title,playlist=get_channel(yt)
    print('OAuth baglantisi BASARILI | Kanal:',title,'| ID:',channel_id)
    print('Herhangi bir video yuklenmedi veya yayinlanmadi.')
    if args.action=='snapshot':snapshots(yt,playlist,args.max_videos)
if __name__=='__main__':main()
