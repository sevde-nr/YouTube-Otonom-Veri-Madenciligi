"""Public YouTube metadata research; NO downloading or reusing third-party videos.

YouTube search statistics are observational only. This is NOT the trained growth model.
An existing OAuth session can be reused in the local project; no separate API key needed.
"""
from __future__ import annotations
import argparse
import csv
import importlib.util
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi
OUT = ROOT / 'outputs' / 'automation' / 'research.json'
CACHE = OUT.with_name('research_cache.json')
DATA = ROOT / 'data' / 'processed' / 'youtube_dataset_model_ready_growth.csv'
KEYWORDS = ('gps', 'navigation', 'satellite', 'satellites', 'gnss', 'trilateration')
QUERIES = ['how GPS works shorts', 'how do GPS satellites work shorts', 'GPS navigation explained shorts']


def service():
    path = ROOT / 'src' / '15_youtube_channel.py'
    spec = importlib.util.spec_from_file_location('youtube_existing_auth', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.service()


def iso_seconds(s):
    """YouTube ISO-8601 duration, enough for video durations without calendar units."""
    m = re.fullmatch(r'P(?:([0-9]+)D)?T?(?:([0-9]+)H)?(?:([0-9]+)M)?(?:([0-9]+)S)?', s or '')
    if not m:
        return None
    d, h, minute, sec = (int(x or 0) for x in m.groups())
    return d * 86400 + h * 3600 + minute * 60 + sec


def to_utc(s):
    return datetime.fromisoformat(s.replace('Z', '+00:00')).astimezone(timezone.utc)


def choose(records):
    """Select an explainable GPS hook angle based on titles, not a viral prediction."""
    weights = {
        'how_gps_works': ('how', 'work', 'gps'),
        'satellite_signals': ('satellite', 'signal', 'space'),
        'gps_accuracy': ('accur', 'precis', 'location'),
    }
    scores = {k: 0.0 for k in weights}
    for r in records:
        t = r.get('title', '').lower()
        # Damped, observational view/age weighting; no channel-future prediction.
        rate = max(0.0, float(r.get('lifetime_views_per_day') or 0))
        score = min(12.0, math.log1p(rate))
        for k, terms in weights.items():
            if any(token in t for token in terms):
                scores[k] += score
    selected = max(scores, key=scores.get) if any(scores.values()) else 'how_gps_works'
    return selected, scores


def fetch_live(max_days=45, max_search_calls=3):
    queries = list(dict.fromkeys(' '.join(q.lower().split()) for q in QUERIES))
    now = datetime.now(timezone.utc)
    cache_key = {'queries': queries, 'max_days': max_days}
    try:
        cached = json.loads(CACHE.read_text(encoding='utf-8'))
        age = now - to_utc(cached['fetched_at_utc'])
        if cached['key'] == cache_key and timedelta(0) <= age < timedelta(hours=6):
            return cached['records'], {'cache_hit': True, 'search_calls': 0,
                                        'video_details_calls': 0, 'fetched_at_utc': cached['fetched_at_utc']}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if len(queries) > max_search_calls:
        raise RuntimeError('Arastirma sorgulari bu calistirmanin arama kotasini asiyor.')
    yt = service()
    after = (datetime.now(timezone.utc) - timedelta(days=max_days)).isoformat().replace('+00:00', 'Z')
    ids = []
    for q in queries:
        result = yt.search().list(part='id', type='video', q=q, publishedAfter=after,
                                  order='relevance', maxResults=25, safeSearch='moderate',
                                  relevanceLanguage='en').execute(num_retries=3)
        ids += [x['id']['videoId'] for x in result.get('items', []) if x.get('id', {}).get('videoId')]
    ids = list(dict.fromkeys(ids))
    now = datetime.now(timezone.utc)
    records = []
    for k in range(0, len(ids), 50):
        result = yt.videos().list(part='snippet,statistics,contentDetails', id=','.join(ids[k:k+50])).execute(num_retries=3)
        for x in result.get('items', []):
            title = x.get('snippet', {}).get('title', '')
            if not any(word in title.lower() for word in KEYWORDS):
                continue
            dur = iso_seconds(x.get('contentDetails', {}).get('duration', ''))
            if not dur or dur > 180 or dur < 5:
                continue
            published = x.get('snippet', {}).get('publishedAt', '')
            try:
                age_days = max(1, (now - to_utc(published)).total_seconds()/86400)
            except Exception:
                continue
            views = int(x.get('statistics', {}).get('viewCount', 0) or 0)
            records.append({'video_id':x['id'], 'title':title, 'published_at':published,
                            'duration_seconds':dur, 'view_count':views,
                            'lifetime_views_per_day':round(views/age_days, 2),
                            'channel_title':x.get('snippet', {}).get('channelTitle', '')})
    records.sort(key=lambda x: x['lifetime_views_per_day'], reverse=True)
    fetched_at = now.isoformat()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({'key': cache_key, 'fetched_at_utc': fetched_at,
                                 'records': records}, ensure_ascii=False), encoding='utf-8')
    return records, {'cache_hit': False, 'search_calls': len(queries),
                     'video_details_calls': (len(ids) + 49) // 50, 'fetched_at_utc': fetched_at}


def fetch_historical(limit=1000):
    require_usable(DATA, 'derived')
    records=[]
    with DATA.open(encoding='utf-8-sig', newline='') as f:
        for x in csv.DictReader(f):
            title = x.get('title', '')
            if x.get('topic','') != 'Technology' or not any(w in title.lower() for w in KEYWORDS):
                continue
            try:
                duration=float(x.get('duration_seconds') or 0)
                rate=float(x.get('views_per_day') or 0)
            except ValueError:
                continue
            if not 5<=duration<=180: continue
            records.append({'video_id':x.get('video_id',''), 'title':title,
                            'published_at':x.get('published_at',''),
                            'duration_seconds':round(duration,1),
                            'view_count':int(float(x.get('view_count') or 0)),
                            'lifetime_views_per_day':round(rate,2),
                            'channel_title':x.get('channel_title','')})
    return sorted(records, key=lambda x:x['lifetime_views_per_day'], reverse=True)[:limit]


def research(live=False):
    if live:
        require_derived_allowed('16 canli arastirma (aci skorlama)')
    try:
        records, api_usage = fetch_live() if live else (fetch_historical(), None)
    except Exception as exc:
        if not live:
            raise
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.with_name('research_error.json').write_text(json.dumps({
            'at_utc': datetime.now(timezone.utc).isoformat(),
            'error_type': type(exc).__name__,
            'http_status': getattr(getattr(exc, 'resp', None), 'status', None),
        }, indent=2), encoding='utf-8')
        raise RuntimeError('Canli arastirma basarisiz. research_error.json dosyasini kontrol edin.') from exc
    angle, scores = choose(records)
    if len(records) < 10:
        angle = 'how_gps_works'  # A tiny observational sample must not choose an aggressive angle.
    report = {'created_at_utc':datetime.now(timezone.utc).isoformat(),
              'source':'youtube_data_api_live' if live else 'local_historical_growth_csv',
              'search_queries':QUERIES if live else [],
              'api_usage_excluding_retries':api_usage,
              'topic_scope':'Technology / GPS pilot (single-topic asset compatibility)',
              'eligible_video_count':len(records), 'chosen_angle':angle,
              'sample_adequacy_warning':('GPS sample too small for meaningful ranking; editorial fallback.' if len(records)<10 else None),
              'angle_scores':{k:round(v,2) for k,v in scores.items()},
              'video_examples':records[:15],
              'limitations':['No video media is downloaded or reused.',
                             'Lifetime views/day is a biased descriptive metric, not forecast.',
                             'Sample is search-selected; success does not imply causation.',
                             'Current scenes are GPS-only; arbitrary-topic auto publishing disabled.']}
    if not records:
        raise RuntimeError('GPS ile ilgili uygun video metadata bulunamadi; bos veriden otomatik karar verilmedi.')
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Araştırma kaynağı:',report['source'],'| N=',len(records))
    print('Öne çıkan GPS açısı:',angle,'| Rapor:',OUT)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--live',action='store_true',help='Google OAuth ile güncel YouTube API verilerini alır')
    args=p.parse_args()
    research(args.live)
