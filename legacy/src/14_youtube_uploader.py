from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT / 'outputs' / 'video_render' / 'shorts_draft.mp4'
DEFAULT_SCRIPT = ROOT / 'outputs' / 'content_generation' / 'video_script_draft.json'
DEFAULT_CLIENT = ROOT / 'secrets' / 'youtube_oauth_client.json'
DEFAULT_TOKEN = ROOT / 'secrets' / 'youtube_oauth_token.json'
LOG = ROOT / 'outputs' / 'youtube_upload' / 'upload_result.json'
SCOPE = ['https://www.googleapis.com/auth/youtube.upload', 'https://www.googleapis.com/auth/youtube.readonly']


def main():
    p = argparse.ArgumentParser(description='YouTube ozel video yukleyici. Varsayilan: dry run.')
    p.add_argument('--video', type=Path, default=DEFAULT_VIDEO)
    p.add_argument('--script', type=Path, default=DEFAULT_SCRIPT)
    p.add_argument('--client-secret', type=Path, default=DEFAULT_CLIENT)
    p.add_argument('--token-file', type=Path, default=DEFAULT_TOKEN)
    p.add_argument('--upload', action='store_true', help='Gercek yuklemeyi baslat')
    p.add_argument('--approve', action='store_true', help='Video ve metadata icerigini insan kontrol etti')
    p.add_argument('--title', default=None)
    args = p.parse_args()

    if not args.video.is_file():
        raise SystemExit('MP4 bulunamadi: ' + str(args.video))
    if not args.script.is_file():
        raise SystemExit('Senaryo JSON bulunamadi: ' + str(args.script))
    draft = json.loads(args.script.read_text(encoding='utf-8'))
    title = (args.title or draft.get('title') or 'Educational Short')[:100]
    description = str(draft.get('description') or draft.get('youtube_description') or 'Educational short. #Shorts')
    if '#Shorts' not in description:
        description += '\n#Shorts'
    status = draft.get('fact_check_status', 'NOT_VERIFIED')
    print('Video:', args.video)
    print('Baslik:', title)
    print('Kaynak dogrulama:', status)
    print('Yukleme gizliligi: private')
    if not args.upload:
        print('DRY RUN: YouTube API cagirilmayacak. Yuklemek icin --upload --approve kullan.')
        return
    if not args.approve:
        raise SystemExit('Yukleme engellendi: --approve gerekli.')
    if status != 'VERIFIED':
        raise SystemExit('Yukleme engellendi: fact_check_status VERIFIED degil. Once kaynaklari dogrula.')
    if not args.client_secret.is_file():
        raise SystemExit('OAuth client JSON bulunamadi: ' + str(args.client_secret))
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload
    except ImportError:
        raise SystemExit('Kur: pip install google-api-python-client google-auth-oauthlib google-auth-httplib2')

    args.token_file.parent.mkdir(parents=True, exist_ok=True)
    creds = None
    if args.token_file.is_file():
        creds = Credentials.from_authorized_user_file(str(args.token_file), SCOPE)
        if not creds.has_scopes(SCOPE):
            creds = None
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    if not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(str(args.client_secret), SCOPE)
        creds = flow.run_local_server(port=0, access_type='offline', prompt='consent')
    args.token_file.write_text(creds.to_json(), encoding='utf-8')

    yt = build('youtube', 'v3', credentials=creds, cache_discovery=False)
    body = {
        'snippet': {'title': title, 'description': description, 'categoryId': '27'},
        'status': {'privacyStatus': 'private', 'selfDeclaredMadeForKids': False, 'containsSyntheticMedia': True}
    }
    media = MediaFileUpload(str(args.video), mimetype='video/mp4', resumable=True, chunksize=8*1024*1024)
    req = yt.videos().insert(part='snippet,status', body=body, media_body=media)
    response = None
    while response is None:
        progress, response = req.next_chunk()
        if progress:
            print(f'Yukleme: {progress.progress()*100:.1f}%')
    LOG.parent.mkdir(parents=True, exist_ok=True)
    result = {'video_id': response['id'], 'url': 'https://www.youtube.com/watch?v=' + response['id'], 'uploaded_at': datetime.now(timezone.utc).isoformat(), 'privacy': 'private'}
    LOG.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Gizli video yuklendi:', result['url'])

if __name__ == '__main__':
    main()
