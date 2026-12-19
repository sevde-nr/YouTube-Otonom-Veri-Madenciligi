"""OAuth and read-only channel inspection. Does not upload or publish anything.

OAuth (user consent, for the own channel) is separate from the API key used by the data collector:
this module never reads the API key, and the collector never reads OAuth tokens.
Scopes are minimal: youtube.upload (insert only) + youtube.readonly (verify channel/video).
The token is stored via oauth_store (Windows: DPAPI-encrypted secrets/*.dpapi; never logged or committed).
"""
from __future__ import annotations
import argparse, csv, json
from datetime import datetime, timezone
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import oauth_store  # noqa: E402
CLIENT = ROOT / 'secrets' / 'youtube_oauth_client.json'
SNAPSHOT = ROOT / 'outputs/youtube_own_snapshots/channel_snapshots_v2.csv'
TOKEN = ROOT / 'secrets' / 'youtube_oauth_token.json'
SCOPES = [
    'https://www.googleapis.com/auth/youtube.upload',
    'https://www.googleapis.com/auth/youtube.readonly',
]

class AuthRequired(RuntimeError):
    """Unattended run cannot continue: the stored token is missing, revoked or lacks scopes.
    A browser consent is never opened in unattended mode; the user runs `youtube-auth` once."""


def authorize(interactive=True):
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google.auth.exceptions import RefreshError, TransportError
    except ImportError as exc:
        raise SystemExit('Eksik paket: python -m pip install -r requirements.txt') from exc
    if not CLIENT.is_file():
        raise SystemExit('OAuth JSON eksik: ' + str(CLIENT) + '\nGoogle Cloud > OAuth clients > Desktop app JSON dosyasini buraya yerlestirin.')
    creds = None
    stored = oauth_store.load(TOKEN)
    if stored:
        try:
            creds = Credentials.from_authorized_user_info(json.loads(stored), SCOPES)
            if not creds.has_scopes(SCOPES):
                creds = None
        except (ValueError, KeyError):
            creds = None
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError:  # revoked / expired grant: only a new user consent fixes it
            if not interactive:
                raise AuthRequired('OAuth yetkisi gecersiz (yenilenemedi); `python auto_shorts.py youtube-auth` gerekli.') from None
            creds = None
        except TransportError as exc:  # network: transient, not an authorization problem
            raise RuntimeError('OAuth yenileme icin ag hatasi: ' + type(exc).__name__) from None
    if not creds or not creds.valid:
        if not interactive:
            raise AuthRequired('Gecerli OAuth token yok; otomatik modda tarayici onayi acilmaz. `python auto_shorts.py youtube-auth` calistirin.')
        flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT), SCOPES)
        # Loopback redirect on 127.0.0.1 (random port); the browser shows Google's consent screen.
        creds = flow.run_local_server(host='127.0.0.1', port=0, access_type='offline', prompt='consent')
    where = oauth_store.save(TOKEN, creds.to_json())
    print('OAuth token yerel olarak kaydedildi:', where.name, '(icerik yazdirilmaz)')
    return creds

def service(interactive=True):
    from googleapiclient.discovery import build
    return build('youtube', 'v3', credentials=authorize(interactive), cache_discovery=False)

def get_channel(yt):
    data = yt.channels().list(part='snippet,contentDetails', mine=True).execute(num_retries=3)
    items = data.get('items', [])
    if len(items) != 1:
        raise RuntimeError('OAuth oturumunda tam bir kanal dogrulanamadi.')
    channel = items[0]
    return channel['id'], channel['snippet']['title'], channel['contentDetails']['relatedPlaylists']['uploads']


def snapshots(yt, uploads_playlist, count, channel_id):
    ids = []
    token = None
    while len(ids) < count:
        result = yt.playlistItems().list(
            part='contentDetails', playlistId=uploads_playlist,
            maxResults=min(50, count - len(ids)), pageToken=token,
        ).execute(num_retries=3)
        ids.extend(item['contentDetails']['videoId'] for item in result.get('items', []))
        next_token = result.get('nextPageToken')
        if not next_token or next_token == token:
            break
        token = next_token
    return snapshot_ids(yt, channel_id, ids)


def snapshot_ids(yt, channel_id, ids):
    ids = list(dict.fromkeys(ids))
    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for offset in range(0, len(ids), 50):
        requested = ids[offset:offset + 50]
        result = yt.videos().list(
            part='snippet,statistics,status,contentDetails', id=','.join(requested),
        ).execute(num_retries=3)
        videos = {item['id']: item for item in result.get('items', [])}
        for video_id in requested:
            item = videos.get(video_id, {})
            snippet = item.get('snippet', {})
            if item and snippet.get('channelId') != channel_id:
                raise RuntimeError('Snapshot yanitinda farkli kanala ait video var.')
            stats = item.get('statistics', {})
            rows.append({
                'snapshot_at_utc': now, 'channel_id': channel_id, 'video_id': video_id,
                'status': 'ok' if item else 'not_returned',
                'title': snippet.get('title', ''), 'published_at': snippet.get('publishedAt', ''),
                'duration_iso': item.get('contentDetails', {}).get('duration', ''),
                'privacy': item.get('status', {}).get('privacyStatus', ''),
                'view_count': stats.get('viewCount', ''),
                'like_count': stats.get('likeCount', ''),
                'comment_count': stats.get('commentCount', ''),
            })
    if rows:
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        with SNAPSHOT.open('a', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerows(rows)
    print(f'{len(rows)} snapshot kaydi: {SNAPSHOT}')
    return rows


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
    if args.action=='snapshot':snapshots(yt,playlist,args.max_videos,channel_id)
if __name__=='__main__':main()
