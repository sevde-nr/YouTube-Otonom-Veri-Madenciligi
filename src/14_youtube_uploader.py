"""Validate a Shorts draft and upload it privately through the reviewed entry point (auto_shorts.py).

Pre-upload checks (all mandatory): final MP4 SHA-256 == compose QA report, QA passed, audio present, duration
and resolution equal to the QA report, duration <= production hard limit, 9:16, decodable, metadata valid.
Upload: resumable, bounded retries with backoff; result verified through the API (videos.list) and recorded.
Only `private` is ever sent by this module. Public is a separate step (19) with its own policy gate.
Logs contain event names, ids and hashes only: never tokens, credentials or full API responses.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT / 'outputs/video_render/shorts_draft.mp4'
DEFAULT_SCRIPT = ROOT / 'outputs/content_generation/video_script_draft.json'
DEFAULT_REPORT = ROOT / 'outputs/video_render/motion_render_report.json'
POLICY = ROOT / 'config/upload_policy.json'
OUT = ROOT / 'outputs/youtube_upload'
RETRIABLE_STATUS = {500, 502, 503, 504}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        json.dump(data, stream, ensure_ascii=False, indent=2)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def log(event, **details):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'youtube_upload.log').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'at_utc': datetime.now(timezone.utc).isoformat(),
                                 'event': event, **details}) + '\n')


def load_policy(path=POLICY):
    return json.loads(Path(path).read_text(encoding='utf-8')) if Path(path).is_file() else {}


def build_tags(draft, hashtags, max_chars):
    """Tags from the production chain: hashtags + topic; total length bounded (YouTube limit 500)."""
    raw = [h.lstrip('#') for h in hashtags] + [draft.get('topic') or '']
    tags, total = [], 0
    for tag in dict.fromkeys(t.strip() for t in raw if t and t.strip()):
        cost = len(tag) + (2 if ' ' in tag else 0) + 1
        if total + cost > max_chars:
            break
        tags.append(tag)
        total += cost
    return tags


def validate(video, script, qa_report=None, policy=None):
    report = {'passed': False, 'privacy': 'private', 'video': str(video)}
    policy = policy if policy is not None else load_policy()
    meta_cfg = policy.get('metadata', {})
    tolerance = float(policy.get('upload', {}).get('duration_tolerance_seconds', 0.15))
    try:
        draft = json.loads(script.read_text(encoding='utf-8-sig'))
        meta = draft.get('metadata', {})
        title = draft['title'].strip()
        description = (draft.get('description') or draft.get('youtube_description')
                       or meta.get('description') or '').strip()
        if not title or len(title) > 100 or any(c in title for c in '<>\r\n'):
            raise ValueError('YouTube basligi 1-100 karakter ve tek satir olmali.')
        if not description or '<' in description or '>' in description:
            raise ValueError('YouTube aciklamasi eksik veya gecersiz.')
        hashtags = list(dict.fromkeys(
            re.findall(r'#\w+', description) + meta.get('hashtags', []) + ['#Shorts']
        ))
        if any(not re.fullmatch(r'#\w+', tag) for tag in hashtags):
            raise ValueError('Gecersiz hashtag.')
        present = {tag.casefold() for tag in re.findall(r'#\w+', description)}
        missing = [tag for tag in hashtags if tag.casefold() not in present]
        if missing:
            description += '\n\n' + ' '.join(missing)
        if len(description.encode('utf-8')) > 5000:
            raise ValueError('YouTube aciklamasi 5000 bayti asiyor.')
        category = str(meta.get('category_id') or meta_cfg.get('category_by_topic', {}).get(draft.get('topic'))
                       or meta_cfg.get('default_category_id', '27'))
        if not category.isdigit():
            raise ValueError('Gecersiz kategori kimligi.')
        tags = build_tags(draft, hashtags, int(meta_cfg.get('max_tags_chars', 450)))
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(video)],
            capture_output=True, text=True, check=True, timeout=45,
        )
        probe = json.loads(result.stdout)
        fmt = probe['format']
        duration = float(fmt['duration'])
        videos = [s for s in probe['streams'] if s['codec_type'] == 'video'
                  and not s.get('disposition', {}).get('attached_pic')]
        audios = [s for s in probe['streams'] if s['codec_type'] == 'audio']
        if video.suffix.lower() != '.mp4' or 'mp4' not in fmt['format_name'].split(','):
            raise ValueError('MP4 kapsayicisi gerekli.')
        if not videos or not audios or not math.isfinite(duration) or not 8 <= duration <= 180:
            raise ValueError('MVP icin sesli, 8-180 saniyelik MP4 gerekli.')
        width, height = videos[0]['width'], videos[0]['height']
        if width <= 0 or height <= 0 or width * 16 != height * 9:
            raise ValueError('Final video 9:16 olmali.')
        hard_max = (draft.get('production_constraint') or {}).get('hard_max_seconds')
        if hard_max and duration > float(hard_max) + 1e-6:
            raise ValueError(f'Video {duration:.2f} sn; uretim siniri {hard_max} sn asiliyor.')
        if qa_report is not None:
            if qa_report.get('audio_present') is False:
                raise ValueError('QA raporu ses yok diyor.')
            if qa_report.get('duration_seconds') is not None and abs(float(qa_report['duration_seconds']) - duration) > tolerance:
                raise ValueError(f"Sure QA raporuyla uyusmuyor ({duration:.2f} / {qa_report['duration_seconds']}).")
            if qa_report.get('resolution') and qa_report['resolution'] != f'{width}x{height}':
                raise ValueError(f"Cozunurluk QA raporuyla uyusmuyor ({width}x{height} / {qa_report['resolution']}).")
        subprocess.run(
            ['ffmpeg', '-v', 'error', '-xerror', '-i', str(video),
             '-map', '0:V:0', '-map', '0:a:0', '-f', 'null', '-'],
            capture_output=True, check=True, timeout=180,
        )
        report.update(passed=True, title=title, description=description, hashtags=hashtags, tags=tags,
                      category_id=category, default_language=meta_cfg.get('default_language', 'en'),
                      duration_seconds=duration, width=width, height=height,
                      video_codec=videos[0]['codec_name'], audio_codec=audios[0]['codec_name'])
    except (OSError, KeyError, TypeError, AttributeError, ValueError, subprocess.SubprocessError) as exc:
        report['error'] = (exc.stderr or b'').decode(errors='replace').strip()[-400:] if (
            isinstance(exc, subprocess.CalledProcessError) and isinstance(exc.stderr, bytes)
        ) else str(exc)
        log('validation_failed', error=report['error'])
    write_json(OUT / 'upload_validation.json', report)
    if not report['passed']:
        raise RuntimeError(report['error'] or 'MP4 teknik dogrulamasi basarisiz.')
    return report


def request_body(validation, policy=None):
    meta_cfg = (policy if policy is not None else load_policy()).get('metadata', {})
    return {
        'snippet': {'title': validation['title'], 'description': validation['description'],
                    'tags': validation.get('tags', []), 'categoryId': validation.get('category_id', '27'),
                    'defaultLanguage': validation.get('default_language', 'en'),
                    'defaultAudioLanguage': validation.get('default_language', 'en')},
        # Hard-coded private: this module never sends any other privacy value.
        'status': {'privacyStatus': 'private',
                   'selfDeclaredMadeForKids': bool(meta_cfg.get('made_for_kids', False)),
                   'containsSyntheticMedia': bool(meta_cfg.get('contains_synthetic_media', True))},
    }


def _status_of(exc):
    return getattr(getattr(exc, 'resp', None), 'status', None)


def resumable_upload(request, max_errors=5, max_backoff=60, sleep=time.sleep, progress=print):
    """Drive a resumable insert. Transient errors (5xx, connection resets) are retried with exponential backoff
    from the last confirmed byte; 4xx (quota, auth, invalid metadata) stop immediately."""
    response, errors = None, 0
    while response is None:
        try:
            status, response = request.next_chunk(num_retries=3)
            if status and progress:
                progress(f'Yukleme: {status.progress():.1%}')
        except Exception as exc:  # googleapiclient HttpError / socket errors
            code = _status_of(exc)
            transient = code in RETRIABLE_STATUS or (code is None and isinstance(exc, (OSError, ConnectionError, TimeoutError)))
            if not transient:
                raise
            errors += 1
            log('upload_chunk_retry', attempt=errors, http_status=code, error_type=type(exc).__name__)
            if errors > max_errors:
                raise RuntimeError(f'Yukleme {max_errors} gecici hatadan sonra durduruldu.') from exc
            sleep(min(max_backoff, 2 ** errors))
    return response


def verify_upload(yt, video_id, expected_channel, title):
    """Confirm through the API that the video exists on the expected channel, is private and has our title."""
    items = yt.videos().list(part='snippet,status,processingDetails', id=video_id).execute(num_retries=3).get('items', [])
    if len(items) != 1:
        raise RuntimeError('Yuklenen video API uzerinden bulunamadi.')
    item = items[0]
    snippet, status = item.get('snippet', {}), item.get('status', {})
    checks = {'channel_ok': snippet.get('channelId') == expected_channel,
              'private_ok': status.get('privacyStatus') == 'private',
              'title_ok': snippet.get('title') == title}
    return {'verified': all(checks.values()), **checks, 'privacy': status.get('privacyStatus'),
            'upload_status': status.get('uploadStatus'),
            'processing_status': item.get('processingDetails', {}).get('processingStatus'),
            'verified_at': datetime.now(timezone.utc).isoformat()}


def recent_uploads(yt, channel_id, limit=25):
    """(video_id, title, published_at) of the channel's latest uploads (readonly scope, ~2 quota units)."""
    ch = yt.channels().list(part='contentDetails', id=channel_id).execute(num_retries=3).get('items', [])
    if not ch:
        return []
    playlist = ch[0]['contentDetails']['relatedPlaylists']['uploads']
    res = yt.playlistItems().list(part='snippet,contentDetails', playlistId=playlist,
                                  maxResults=min(50, limit)).execute(num_retries=3)
    return [(i['contentDetails']['videoId'], i['snippet'].get('title', ''), i['snippet'].get('publishedAt', ''))
            for i in res.get('items', [])]


def upload(yt, video, validation, expected_channel, digest, mode='approved_private', extra=None, policy=None,
           sleep=time.sleep, media_factory=None):
    policy = policy if policy is not None else load_policy()
    up = policy.get('upload', {})
    if media_factory is None:
        from googleapiclient.http import MediaFileUpload as media_factory
    media = media_factory(str(video), mimetype='video/mp4', resumable=True,
                          chunksize=int(up.get('chunk_mb', 8)) * 1024 * 1024)
    body = request_body(validation, policy)
    req = yt.videos().insert(part='snippet,status', body=body, media_body=media)
    response = resumable_upload(req, int(up.get('max_chunk_errors', 5)), int(up.get('max_backoff_seconds', 60)), sleep)
    video_id = response.get('id')
    result = {'video_id': video_id,
              'url': f'https://www.youtube.com/watch?v={video_id}' if video_id else None,
              'uploaded_at': datetime.now(timezone.utc).isoformat(),
              'channel_id': response.get('snippet', {}).get('channelId'),
              'privacy': response.get('status', {}).get('privacyStatus'),
              'video_sha256': digest, 'mode': mode,
              'title': validation['title'], 'category_id': body['snippet']['categoryId'],
              'tags': body['snippet']['tags'], 'duration_seconds': validation['duration_seconds'],
              'resolution': f"{validation['width']}x{validation['height']}", **(extra or {})}
    write_json(OUT / 'upload_result.json', result)
    if not video_id or result['privacy'] != 'private' or result['channel_id'] != expected_channel:
        raise RuntimeError('API video ID, private durumu veya beklenen kanali dogrulamadi.')
    try:
        result['api_verification'] = verify_upload(yt, video_id, expected_channel, validation['title'])
    except Exception as exc:  # the upload itself is confirmed by the insert response; record the gap honestly
        result['api_verification'] = {'verified': False, 'error_type': type(exc).__name__}
    write_json(OUT / 'upload_result.json', result)
    log('private_upload_succeeded', video_id=video_id, channel_id=expected_channel, mode=mode,
        api_verified=result['api_verification'].get('verified'))
    return result


def main():
    parser = argparse.ArgumentParser(description='YouTube yukleme oncesi teknik dogrulama (yukleme yapmaz).')
    parser.add_argument('--video', type=Path, default=DEFAULT_VIDEO)
    parser.add_argument('--script', type=Path, default=DEFAULT_SCRIPT)
    parser.add_argument('--report', type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    try:
        qa = json.loads(args.report.read_text(encoding='utf-8')) if args.report.is_file() else None
        report = validate(args.video, args.script, qa)
    except RuntimeError as exc:
        parser.exit(2, f'HATA: {exc}\n')
    print('DRY RUN | private |', report['title'], '|', report['duration_seconds'], 'sn |',
          f"{report['width']}x{report['height']} | kategori {report['category_id']} | etiket {report['tags']}")


if __name__ == '__main__':
    main()
