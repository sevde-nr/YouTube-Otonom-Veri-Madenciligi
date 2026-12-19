"""Prospective (forward-looking) YouTube Shorts collector with retention/refresh management.

Why: the historical dataset measured every video once, at different ages, with channel
statistics collected weeks after publication. This collector instead
  * discovers videos shortly after publication (search order=date, not by popularity,
    so the sample is not selected on the outcome),
  * stores pre-publication-valid features (title, tags, duration, publish time) and a
    channel snapshot taken as close to publication as possible,
  * measures views at FIXED ages (default 24 h / 72 h / 168 h) so videos of different
    ages are never compared directly,
  * records every API call against the daily quota buckets,
  * enforces the YouTube API Services storage limits on every run:
      - metadata (title, tags ...) is refreshed before it is 30 days old or deleted,
      - statistics are deleted when they are older than stats_retention_days
        (30 in strict mode; refreshing NEVER extends the life of an old measurement),
      - videos that became private/deleted are removed (only a tombstone is kept,
        itself deleted after retention_days),
      - registered derived artifacts (exports, models) are deleted when their
        source data expires.

Real API runs are refused unless config.compliance.real_api_runs_approved is true.
Only YOUTUBE_API_KEY (environment variable) is used; the key is never logged or stored.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from statistics import median
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'config' / 'collector.json'
DB = ROOT / 'data' / 'prospective' / 'collector.sqlite'
EXPORTS = ROOT / 'data' / 'prospective' / 'exports'
API = 'https://www.googleapis.com/youtube/v3/'
SEARCH_BUCKET, UNIT_BUCKET = 'search', 'units'
# Upper bound for stats_retention_days per mode. In amendment mode the purge ALSO enforces
# 36 calendar months (whichever cutoff is more recent wins), so days are never equated with months.
# Metadata (titles, descriptions ...) is limited to 30 days in both modes.
MODES = {'strict_30d': 30, 'amendment_36m': 1096}
AMENDMENT_MONTHS = 36
LOG = logging.getLogger('prospective_collector')

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL,
  code_version TEXT, config_sha256 TEXT, discovered INTEGER DEFAULT 0, new_videos INTEGER DEFAULT 0,
  snapshots INTEGER DEFAULT 0, purged_rows INTEGER DEFAULT 0, error TEXT);
CREATE TABLE IF NOT EXISTS api_calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, quota_day TEXT NOT NULL,
  bucket TEXT NOT NULL, endpoint TEXT NOT NULL, cost INTEGER NOT NULL, called_at TEXT NOT NULL, ok INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS query_state (
  topic TEXT NOT NULL, query TEXT NOT NULL, last_searched_at TEXT, PRIMARY KEY (topic, query));
CREATE TABLE IF NOT EXISTS query_log (
  run_id TEXT NOT NULL, topic TEXT NOT NULL, query TEXT NOT NULL, window_start TEXT NOT NULL,
  window_end TEXT NOT NULL, returned INTEGER NOT NULL, page_full INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS videos (
  video_id TEXT PRIMARY KEY, channel_id TEXT NOT NULL, published_at TEXT NOT NULL,
  discovered_at TEXT NOT NULL, age_at_discovery_hours REAL NOT NULL, run_id TEXT NOT NULL,
  topic TEXT NOT NULL, query TEXT NOT NULL, title TEXT NOT NULL, tags_json TEXT NOT NULL,
  has_description INTEGER NOT NULL, category_id TEXT, default_language TEXT, default_audio_language TEXT,
  duration_seconds INTEGER NOT NULL, definition TEXT, caption TEXT, made_for_kids INTEGER, last_updated TEXT);
CREATE TABLE IF NOT EXISTS video_snapshots (
  video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE, horizon TEXT NOT NULL,
  run_id TEXT NOT NULL, measured_at TEXT NOT NULL, age_hours REAL NOT NULL, status TEXT NOT NULL,
  view_count INTEGER, like_count INTEGER, comment_count INTEGER, PRIMARY KEY (video_id, horizon));
CREATE TABLE IF NOT EXISTS channel_snapshots (
  channel_id TEXT NOT NULL, run_id TEXT NOT NULL, measured_at TEXT NOT NULL,
  subscriber_count INTEGER, subscribers_hidden INTEGER, video_count INTEGER, view_count INTEGER,
  PRIMARY KEY (channel_id, run_id));
CREATE TABLE IF NOT EXISTS removed_videos (
  video_id TEXT PRIMARY KEY, removed_at TEXT NOT NULL, reason TEXT NOT NULL, age_hours REAL);
CREATE TABLE IF NOT EXISTS derived_artifacts (
  path TEXT PRIMARY KEY, kind TEXT NOT NULL, created_at TEXT NOT NULL, expires_at TEXT NOT NULL,
  compliance_mode TEXT NOT NULL, sha256 TEXT);
CREATE INDEX IF NOT EXISTS idx_videos_published ON videos(published_at);
"""


class QuotaExceeded(RuntimeError):
    pass


def utcnow():
    return datetime.now(timezone.utc)


def iso(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def parse_ts(value):
    return datetime.fromisoformat(str(value).replace('Z', '+00:00')).astimezone(timezone.utc)


def iso_seconds(value):
    match = re.fullmatch(r'P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?', value or '')
    if not match or not any(match.groups()):
        return None
    d, h, m, s = (int(x or 0) for x in match.groups())
    return d * 86400 + h * 3600 + m * 60 + s


def as_int(value):
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def quota_day(now):
    """YouTube quotas reset at midnight Pacific Time."""
    try:
        from zoneinfo import ZoneInfo
        return now.astimezone(ZoneInfo('America/Los_Angeles')).date().isoformat()
    except Exception:  # Windows without tzdata: conservative fixed UTC-8
        return (now.astimezone(timezone.utc) - timedelta(hours=8)).date().isoformat()


def load_config(path=CONFIG):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    horizons = cfg['horizons_hours']
    if sorted(horizons) != horizons or not horizons or horizons[0] <= 0:
        raise ValueError('horizons_hours artan pozitif liste olmali.')
    tol = cfg['horizon_tolerance_hours']
    if tol * 2 >= min(b - a for a, b in zip([0] + horizons, horizons)):
        raise ValueError('horizon_tolerance_hours ufuk araliklarina gore cok buyuk.')
    if cfg['search_order'] not in ('date',):
        raise ValueError("Sonuca gore secim yanliligini onlemek icin search_order 'date' olmali.")
    comp = dict(cfg.get('compliance') or {})
    mode = comp.get('mode', 'strict_30d')
    if mode not in MODES:
        raise ValueError(f'compliance.mode gecersiz: {mode}')
    if mode == 'amendment_36m':
        accepted = comp.get('amendment_accepted_on')
        if not accepted:
            raise ValueError('amendment_36m icin compliance.amendment_accepted_on (YYYY-AA-GG) zorunlu.')
        date.fromisoformat(accepted)
    cfg['compliance'] = {'mode': mode, 'amendment_accepted_on': comp.get('amendment_accepted_on'),
                         'real_api_runs_approved': comp.get('real_api_runs_approved') is True}
    if not 1 <= cfg['retention_days'] <= 30:
        raise ValueError('retention_days 1-30 arasinda olmali (YouTube API 30 gun siniri).')
    cfg.setdefault('stats_retention_days', cfg['retention_days'])
    if not 1 <= cfg['stats_retention_days'] <= MODES[mode]:
        raise ValueError(f'stats_retention_days {mode} modunda 1-{MODES[mode]} arasinda olmali.')
    if cfg['stats_retention_days'] * 24 < cfg['stop_tracking_after_hours']:
        raise ValueError('stats_retention_days son ufuk olcumunden once doluyor.')
    cfg.setdefault('refresh_metadata', True)
    cfg.setdefault('refresh_before_expiry_days', 5)
    if not 0 < cfg['refresh_before_expiry_days'] < cfg['retention_days']:
        raise ValueError('refresh_before_expiry_days 0 ile retention_days arasinda olmali.')
    end = cfg.get('collection_end_utc')
    if end:
        cfg['collection_end_utc'] = iso(parse_ts(end))
    cfg.setdefault('runs_per_day', 6)
    if cfg['runs_per_day'] < 1 or 24 / cfg['runs_per_day'] > 2 * tol:
        raise ValueError('runs_per_day cok dusuk: iki calisma arasi 2*horizon_tolerance_hours degerini asiyor, ufuklar kacar.')
    return cfg


def collection_ended(cfg, now):
    """Hard stop: no API call of any kind at or after collection_end_utc (local purge still runs)."""
    end = cfg.get('collection_end_utc')
    return bool(end) and now >= parse_ts(end)


def months_before(dt, months):
    """Same wall-clock time `months` calendar months earlier (day clipped to month length)."""
    import calendar
    total = dt.year * 12 + (dt.month - 1) - months
    year, month = divmod(total, 12)
    day = min(dt.day, calendar.monthrange(year, month + 1)[1])
    return dt.replace(year=year, month=month + 1, day=day)


def stats_cutoff(cfg, now):
    cutoff = now - timedelta(days=cfg['stats_retention_days'])
    if cfg['compliance']['mode'] == 'amendment_36m':
        cutoff = max(cutoff, months_before(now, AMENDMENT_MONTHS))
    return cutoff


def derived_metrics_allowed(cfg):
    return cfg['compliance']['mode'] == 'amendment_36m'


def config_sha(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def code_version():
    try:
        out = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True,
                             text=True, timeout=10)
        dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() + ('-dirty' if dirty.stdout.strip() else '') if out.returncode == 0 else 'unknown'
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


class YouTubeClient:
    """Minimal YouTube Data API v3 client. Never puts the key into errors or logs."""

    def __init__(self, api_key, timeout=30, attempts=4):
        if not api_key:
            raise ValueError('YOUTUBE_API_KEY ortam degiskeni tanimli degil.')
        self._key = api_key
        self.timeout, self.attempts = timeout, attempts

    def _redact(self, text):
        return str(text).replace(self._key, '***')

    def get(self, endpoint, params):
        url = API + endpoint + '?' + urlencode({**params, 'key': self._key})
        for attempt in range(self.attempts):
            try:
                with urlopen(url, timeout=self.timeout) as response:
                    return json.load(response)
            except HTTPError as error:
                detail = self._redact(error.read(500).decode('utf-8', errors='replace'))
                if error.code in (429, 500, 502, 503, 504) and attempt < self.attempts - 1:
                    time.sleep(2 ** attempt)
                    continue
                if error.code == 403 and 'quota' in detail.lower():
                    raise QuotaExceeded(f'YouTube API kota hatasi ({endpoint}).') from None
                raise RuntimeError(f'YouTube API HTTP {error.code} ({endpoint}): {detail}') from None
            except (URLError, TimeoutError) as error:
                if attempt < self.attempts - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f'Baglanti hatasi ({endpoint}): {type(error).__name__}') from None
        raise RuntimeError('API istegi tamamlanamadi.')


def real_client(cfg):
    """The only way main() obtains a networked client: requires explicit user approval in config."""
    if not cfg['compliance']['real_api_runs_approved']:
        raise RuntimeError('Gercek API calismasi onaylanmadi (compliance.real_api_runs_approved=false). '
                           'Once `plan` ciktisini (kota, yontem, orneklem) kullaniciya sun.')
    return YouTubeClient(os.getenv('YOUTUBE_API_KEY', '').strip())


class Collector:
    def __init__(self, conn, client, cfg, run_id, now):
        self.conn, self.client, self.cfg, self.run_id, self.now = conn, client, cfg, run_id, now
        self.day = quota_day(now)

    # --- quota -------------------------------------------------------------------
    def used(self, bucket):
        row = self.conn.execute('SELECT COALESCE(SUM(cost),0) FROM api_calls WHERE quota_day=? AND bucket=?',
                                (self.day, bucket)).fetchone()
        return int(row[0])

    def call(self, endpoint, params):
        bucket = SEARCH_BUCKET if endpoint == 'search' else UNIT_BUCKET
        limit = self.cfg['daily_search_call_budget'] if bucket == SEARCH_BUCKET else self.cfg['daily_unit_budget']
        if self.used(bucket) + 1 > limit:
            raise QuotaExceeded(f'Gunluk {bucket} butcesi doldu ({limit}).')
        ok = 0
        try:
            result = self.client.get(endpoint, params)
            ok = 1
            return result
        finally:
            self.conn.execute('INSERT INTO api_calls(run_id,quota_day,bucket,endpoint,cost,called_at,ok) VALUES (?,?,?,?,?,?,?)',
                              (self.run_id, self.day, bucket, endpoint, 1, iso(utcnow()), ok))
            self.conn.commit()

    # --- discovery -----------------------------------------------------------------
    def due_queries(self):
        """Topic-balanced rotation: one query per topic in turn (least recently served topic first),
        and inside a topic the least recently searched query. Never-searched items come first."""
        pairs = [(t, q) for t, qs in self.cfg['queries'].items() for q in qs]
        for topic, query in pairs:
            self.conn.execute('INSERT OR IGNORE INTO query_state(topic,query) VALUES (?,?)', (topic, query))
        wanted = set(pairs)
        state = {(t, q): last for t, q, last in
                 self.conn.execute('SELECT topic, query, last_searched_at FROM query_state') if (t, q) in wanted}
        queues = {}
        for (t, q), last in sorted(state.items(), key=lambda kv: (kv[1] is not None, kv[1] or '', kv[0][1])):
            queues.setdefault(t, []).append((t, q, last))
        def topic_key(t):
            served = [last for _, _, last in queues[t] if last]
            return (len(served) == len(queues[t]) and bool(served), max(served) if served else '', t)
        order = sorted(queues, key=topic_key)
        picked, limit = [], self.cfg['search_calls_per_run']
        while len(picked) < limit and any(queues.values()):
            for t in order:
                if queues[t] and len(picked) < limit:
                    picked.append(queues[t].pop(0))
        return picked

    def discover(self):
        found = {}
        earliest = self.now - timedelta(hours=self.cfg['max_query_window_hours'])
        for topic, query, last in self.due_queries():
            start = max(parse_ts(last), earliest) if last else earliest
            params = {'part': 'id', 'type': 'video', 'q': query, 'order': self.cfg['search_order'],
                      'publishedAfter': iso(start), 'publishedBefore': iso(self.now),
                      'maxResults': self.cfg['max_results_per_search'], 'videoDuration': 'short',
                      'regionCode': self.cfg['region_code'], 'relevanceLanguage': self.cfg['relevance_language'],
                      'safeSearch': 'moderate'}
            result = self.call('search', params)
            ids = [i['id']['videoId'] for i in result.get('items', []) if i.get('id', {}).get('videoId')]
            for vid in ids:
                found.setdefault(vid, (topic, query))  # dedupe across queries: first query wins
            self.conn.execute('INSERT INTO query_log VALUES (?,?,?,?,?,?,?)',
                              (self.run_id, topic, query, iso(start), iso(self.now), len(ids),
                               int(len(ids) >= self.cfg['max_results_per_search'])))
            self.conn.execute('UPDATE query_state SET last_searched_at=? WHERE topic=? AND query=?',
                              (iso(self.now), topic, query))
            self.conn.commit()
        return found

    def fetch_videos(self, ids, part):
        items = {}
        for start in range(0, len(ids), 50):
            chunk = ids[start:start + 50]
            result = self.call('videos', {'part': part, 'id': ','.join(chunk), 'maxResults': 50})
            items.update({item['id']: item for item in result.get('items', []) if 'id' in item})
        return items

    @staticmethod
    def metadata(item):
        snippet, details = item.get('snippet', {}), item.get('contentDetails', {})
        kids = item.get('status', {}).get('madeForKids')
        return {'title': snippet.get('title', ''), 'tags_json': json.dumps(snippet.get('tags', []), ensure_ascii=False),
                'has_description': int(bool((snippet.get('description') or '').strip())),
                'category_id': snippet.get('categoryId'), 'default_language': snippet.get('defaultLanguage'),
                'default_audio_language': snippet.get('defaultAudioLanguage'),
                'definition': details.get('definition'), 'caption': details.get('caption'),
                'made_for_kids': None if kids is None else int(kids)}

    def register(self, found):
        removed = {r[0] for r in self.conn.execute('SELECT video_id FROM removed_videos')}
        existing = {r[0] for r in self.conn.execute('SELECT video_id FROM videos')}
        new_ids = [v for v in found if v not in existing and v not in removed]
        items = self.fetch_videos(new_ids, 'snippet,contentDetails,statistics,status')
        added, channels = 0, set()
        for vid in new_ids:
            item = items.get(vid)
            if not item or item.get('status', {}).get('privacyStatus', 'public') != 'public':
                continue
            snippet, details = item.get('snippet', {}), item.get('contentDetails', {})
            duration = iso_seconds(details.get('duration'))
            if snippet.get('liveBroadcastContent', 'none') != 'none' or duration is None:
                continue
            if not self.cfg['min_duration_seconds'] <= duration <= self.cfg['max_duration_seconds']:
                continue
            try:
                published = parse_ts(snippet['publishedAt'])
            except (KeyError, ValueError):
                continue
            age = (self.now - published).total_seconds() / 3600
            if age < 0:
                continue
            topic, query = found[vid]
            row = {'video_id': vid, 'channel_id': snippet.get('channelId', ''), 'published_at': iso(published),
                   'discovered_at': iso(self.now), 'age_at_discovery_hours': round(age, 3), 'run_id': self.run_id,
                   'topic': topic, 'query': query, 'duration_seconds': duration, 'last_updated': iso(self.now),
                   **self.metadata(item)}
            cols = ','.join(row)
            self.conn.execute(f'INSERT OR IGNORE INTO videos({cols}) VALUES ({",".join("?" * len(row))})',
                              tuple(row.values()))
            self.insert_snapshot(vid, 't0', age, item.get('statistics'))
            channels.add(snippet.get('channelId'))
            added += 1
        self.snapshot_channels(sorted(c for c in channels if c))
        self.conn.commit()
        return added

    def snapshot_channels(self, channel_ids):
        for start in range(0, len(channel_ids), 50):
            chunk = channel_ids[start:start + 50]
            result = self.call('channels', {'part': 'statistics', 'id': ','.join(chunk), 'maxResults': 50})
            for item in result.get('items', []):
                stats = item.get('statistics', {})
                self.conn.execute('INSERT OR REPLACE INTO channel_snapshots VALUES (?,?,?,?,?,?,?)',
                                  (item['id'], self.run_id, iso(self.now), as_int(stats.get('subscriberCount')),
                                   int(bool(stats.get('hiddenSubscriberCount'))), as_int(stats.get('videoCount')),
                                   as_int(stats.get('viewCount'))))

    def insert_snapshot(self, vid, horizon, age, stats):
        status = 'ok' if stats is not None and as_int(stats.get('viewCount')) is not None else 'stats_hidden'
        stats = stats or {}
        self.conn.execute('INSERT OR IGNORE INTO video_snapshots VALUES (?,?,?,?,?,?,?,?,?)',
                          (vid, horizon, self.run_id, iso(self.now), round(age, 3), status,
                           as_int(stats.get('viewCount')), as_int(stats.get('likeCount')),
                           as_int(stats.get('commentCount'))))

    def remove_video(self, vid, reason, age=None):
        """Video no longer public: delete all stored API data, keep only id + reason (for bias analysis)."""
        self.conn.execute('DELETE FROM videos WHERE video_id=?', (vid,))  # cascades to snapshots
        self.conn.execute('INSERT OR REPLACE INTO removed_videos VALUES (?,?,?,?)',
                          (vid, iso(self.now), reason, None if age is None else round(age, 3)))

    @staticmethod
    def unavailable_reason(item):
        if item is None:
            return 'deleted_or_unavailable'
        privacy = item.get('status', {}).get('privacyStatus', 'public')
        return None if privacy == 'public' else f'privacy_{privacy}'

    # --- fixed-horizon tracking -----------------------------------------------------
    def due_snapshots(self):
        tol, stop = self.cfg['horizon_tolerance_hours'], self.cfg['stop_tracking_after_hours']
        since = iso(self.now - timedelta(hours=stop))
        rows = self.conn.execute('SELECT video_id, published_at FROM videos WHERE published_at >= ?', (since,)).fetchall()
        taken = {}
        for vid, horizon in self.conn.execute('SELECT video_id, horizon FROM video_snapshots'):
            taken.setdefault(vid, set()).add(horizon)
        due = {}
        for vid, published in rows:
            age = (self.now - parse_ts(published)).total_seconds() / 3600
            for h in self.cfg['horizons_hours']:
                label = f'h{h}'
                if label not in taken.get(vid, set()) and h - tol <= age <= h + tol:
                    due.setdefault(vid, []).append((label, age))
        return due

    def track(self):
        due = self.due_snapshots()
        items = self.fetch_videos(sorted(due), 'statistics,status')
        count = removed = 0
        for vid, labels in due.items():
            item = items.get(vid)
            reason = self.unavailable_reason(item)
            if reason:
                self.remove_video(vid, reason, labels[0][1])
                removed += 1
                continue
            for label, age in labels:
                self.insert_snapshot(vid, label, age, item.get('statistics'))
                count += 1
        self.conn.commit()
        return count, removed

    # --- metadata refresh (policy: refresh or delete before 30 days) -------------------
    def refresh_due(self):
        if not self.cfg['refresh_metadata']:
            return []
        days = self.cfg['retention_days'] - self.cfg['refresh_before_expiry_days']
        threshold = iso(self.now - timedelta(days=days))
        return [r[0] for r in self.conn.execute(
            'SELECT video_id FROM videos WHERE last_updated <= ? ORDER BY last_updated, video_id', (threshold,))]

    def refresh(self):
        """Re-fetch metadata. Old statistics are NOT refreshed or extended; they expire on their own."""
        ids = self.refresh_due()
        items = self.fetch_videos(ids, 'snippet,contentDetails,status')
        refreshed = removed = 0
        for vid in ids:
            item = items.get(vid)
            reason = self.unavailable_reason(item)
            if reason:
                self.remove_video(vid, reason)
                removed += 1
                continue
            meta = self.metadata(item)
            sets = ','.join(f'{k}=?' for k in meta)
            self.conn.execute(f'UPDATE videos SET {sets}, last_updated=? WHERE video_id=?',
                              (*meta.values(), iso(self.now), vid))
            refreshed += 1
        self.conn.commit()
        return refreshed, removed


def migrate(conn):
    columns = {r[1] for r in conn.execute('PRAGMA table_info(videos)')}
    if 'last_updated' not in columns:  # schema v1 databases
        conn.execute('ALTER TABLE videos ADD COLUMN last_updated TEXT')
        conn.execute('UPDATE videos SET last_updated = discovered_at WHERE last_updated IS NULL')
    run_columns = {r[1] for r in conn.execute('PRAGMA table_info(runs)')}
    for name in ('refreshed', 'removed', 'quality_json'):
        if name not in run_columns:
            conn.execute(f'ALTER TABLE runs ADD COLUMN {name} {"TEXT" if name == "quality_json" else "INTEGER DEFAULT 0"}')
    conn.commit()


def connect(path=DB):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute('PRAGMA foreign_keys = ON')
    conn.executescript(SCHEMA)
    migrate(conn)
    return conn


def db_dir(conn):
    for _, name, file in conn.execute('PRAGMA database_list'):
        if name == 'main' and file:
            return Path(file).resolve().parent
    return None


def register_artifact(conn, path, kind, expires_at, cfg, now=None):
    """Register a file derived from API data so that purge() deletes it when its sources expire."""
    path = Path(path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    conn.execute('INSERT OR REPLACE INTO derived_artifacts VALUES (?,?,?,?,?,?)',
                 (str(path), kind, iso(now or utcnow()), iso(expires_at), cfg['compliance']['mode'], digest))
    conn.commit()


def source_expiry(conn, cfg):
    """Earliest moment at which any currently stored API data must be gone (None if empty)."""
    meta = conn.execute('SELECT MIN(last_updated) FROM videos').fetchone()[0]
    stats = conn.execute('SELECT MIN(measured_at) FROM video_snapshots').fetchone()[0]
    chans = conn.execute('SELECT MIN(measured_at) FROM channel_snapshots').fetchone()[0]
    candidates = []
    if meta:
        candidates.append(parse_ts(meta) + timedelta(days=cfg['retention_days']))
    for value in (stats, chans):
        if value:
            candidates.append(parse_ts(value) + timedelta(days=cfg['stats_retention_days']))
    return min(candidates) if candidates else None


def purge(conn, cfg, now, allowed_roots=None):
    """Delete API data and registered derived files that are past their retention window."""
    meta_cutoff = iso(now - timedelta(days=cfg['retention_days']))
    stats_cut = iso(stats_cutoff(cfg, now))
    removed = 0
    removed += conn.execute('DELETE FROM channel_snapshots WHERE measured_at < ?', (stats_cut,)).rowcount
    removed += conn.execute('DELETE FROM video_snapshots WHERE measured_at < ?', (stats_cut,)).rowcount
    stale = [r[0] for r in conn.execute('SELECT video_id FROM videos WHERE last_updated < ?', (meta_cutoff,))]
    removed += conn.execute('DELETE FROM video_snapshots WHERE video_id IN (SELECT video_id FROM videos WHERE last_updated < ?)',
                            (meta_cutoff,)).rowcount
    removed += conn.execute('DELETE FROM videos WHERE last_updated < ?', (meta_cutoff,)).rowcount
    removed += conn.execute('DELETE FROM removed_videos WHERE removed_at < ?', (meta_cutoff,)).rowcount
    LOG.info('purge: stale_videos=%d', len(stale))
    roots = [Path(r).resolve() for r in (allowed_roots or [ROOT / 'data' / 'prospective', ROOT / 'outputs'])]
    here = db_dir(conn)
    if here:
        roots.append(here)
    for path, expires in conn.execute('SELECT path, expires_at FROM derived_artifacts').fetchall():
        if parse_ts(expires) > now:
            continue
        target = Path(path)
        if not any(target == r or r in target.parents for r in roots):
            LOG.warning('purge: izinli dizin disindaki artefakt silinmedi: %s', target.name)
            continue
        target.unlink(missing_ok=True)
        target.with_name(target.stem + '.manifest.json').unlink(missing_ok=True)
        conn.execute('DELETE FROM derived_artifacts WHERE path=?', (path,))
        removed += 1
    conn.commit()
    return removed


def export(conn, out_dir=EXPORTS, now=None, cfg=None):
    """Versioned wide CSV (one row per video, one column group per horizon) + manifest, registered for purge."""
    now = now or utcnow()
    cfg = cfg or load_config()
    horizons = ['t0'] + [f'h{h}' for h in cfg['horizons_hours']]
    videos = conn.execute('SELECT * FROM videos ORDER BY published_at, video_id')
    columns = [d[0] for d in videos.description]
    rows = [dict(zip(columns, r)) for r in videos.fetchall()]
    snaps = {}
    for vid, horizon, measured, age, status, views, likes, comments in conn.execute(
            'SELECT video_id, horizon, measured_at, age_hours, status, view_count, like_count, comment_count FROM video_snapshots'):
        delay = None if horizon == 't0' else round(age - float(horizon[1:]), 3)
        snaps[(vid, horizon)] = {'measured_at': measured, 'age_hours': age, 'delay_hours': delay, 'status': status,
                                 'views': views, 'likes': likes, 'comments': comments}
    channel = {}
    for cid, measured, subs, hidden, vcount, views in conn.execute(
            'SELECT channel_id, measured_at, subscriber_count, subscribers_hidden, video_count, view_count FROM channel_snapshots ORDER BY measured_at'):
        channel.setdefault(cid, {'channel_measured_at': measured, 'channel_subscribers': subs,
                                 'channel_subscribers_hidden': hidden, 'channel_video_count': vcount,
                                 'channel_view_count': views})  # earliest snapshot = closest to publication
    out_rows = []
    for row in rows:
        record = dict(row)
        record.update(channel.get(row['channel_id'], {}))
        for horizon in horizons:
            for key, value in snaps.get((row['video_id'], horizon), {}).items():
                record[f'{horizon}_{key}'] = value
        out_rows.append(record)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime('%Y%m%dT%H%M%SZ')
    data_file = out_dir / f'prospective_{stamp}.csv'
    fields = sorted({k for r in out_rows for k in r}, key=lambda k: (k not in columns, k))
    with data_file.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    expires = source_expiry(conn, cfg) or now
    digest = hashlib.sha256(data_file.read_bytes()).hexdigest()
    manifest = {'data_file': str(data_file), 'sha256': digest, 'rows': len(out_rows), 'created_at': iso(now),
                'expires_at': iso(expires), 'code_version': code_version(), 'horizons': horizons,
                'compliance_mode': cfg['compliance']['mode'],
                'derived_metrics_allowed': derived_metrics_allowed(cfg),
                'note': 'Contains YouTube API Data; deleted automatically at expires_at. '
                        'Training models / computing derived metrics on it requires derived_metrics_allowed=true.'}
    (out_dir / f'prospective_{stamp}.manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    register_artifact(conn, data_file, 'export', expires, cfg, now)
    return manifest


def quality_report(conn, cfg, now=None):
    """Data-quality checks; 'issues' lists anything that needs attention (never silently fixed)."""
    now = now or utcnow()
    tol = cfg['horizon_tolerance_hours']
    videos = conn.execute('SELECT video_id, published_at, age_at_discovery_hours, title, channel_id FROM videos').fetchall()
    snaps = {}
    for vid, horizon, age, status, views in conn.execute(
            'SELECT video_id, horizon, age_hours, status, view_count FROM video_snapshots'):
        snaps[(vid, horizon)] = (age, status, views)
    coverage, missing, age_violations = {}, 0, 0
    for h in cfg['horizons_hours']:
        eligible = [v for v, pub, disc_age, _, _ in videos
                    if (now - parse_ts(pub)).total_seconds() / 3600 > h + tol and disc_age <= h + tol]
        have = [v for v in eligible if (v, f'h{h}') in snaps]
        coverage[f'h{h}'] = {'eligible': len(eligible), 'measured': len(have),
                             'rate': round(len(have) / len(eligible), 4) if eligible else None}
        missing += len(eligible) - len(have)
        age_violations += sum(1 for (v, lab), (age, _, _) in snaps.items() if lab == f'h{h}' and abs(age - h) > tol)
    order = ['t0'] + [f'h{h}' for h in cfg['horizons_hours']]
    nonmonotonic = 0
    for vid, *_ in videos:
        series = [snaps[(vid, lab)][2] for lab in order if (vid, lab) in snaps and snaps[(vid, lab)][2] is not None]
        nonmonotonic += any(b < a for a, b in zip(series, series[1:]))
    lags = []
    first_channel = dict(conn.execute('SELECT channel_id, MIN(measured_at) FROM channel_snapshots GROUP BY channel_id').fetchall())
    for _, pub, _, _, cid in videos:
        if cid in first_channel:
            lags.append((parse_ts(first_channel[cid]) - parse_ts(pub)).total_seconds() / 3600)
    report = {
        'checked_at': iso(now), 'videos': len(videos), 'horizon_coverage': coverage,
        'missing_horizon_measurements': missing, 'horizon_age_violations': age_violations,
        'nonmonotonic_view_series': nonmonotonic,
        'empty_titles': sum(1 for v in videos if not (v[3] or '').strip()),
        'stats_hidden_snapshots': sum(1 for s in snaps.values() if s[1] != 'ok'),
        'removed_videos': conn.execute('SELECT COUNT(*) FROM removed_videos').fetchone()[0],
        'median_age_at_discovery_h': round(median(v[2] for v in videos), 3) if videos else None,
        'median_channel_snapshot_lag_h': round(median(lags), 3) if lags else None,
    }
    issues = []
    if missing:
        issues.append('missing_horizon_measurements: zamanlayici araligi veya kota sorunu olabilir')
    if age_violations:
        issues.append('horizon_age_violations: ufuk toleransi disinda olcum (kod hatasi)')
    if nonmonotonic:
        issues.append('nonmonotonic_view_series: YouTube sayac duzeltmesi olabilir; etiketlemede isaretle')
    if report['empty_titles']:
        issues.append('empty_titles')
    report['issues'] = issues
    return report


def horizon_feasibility(cfg, now, new_per_day, observed_ages=None):
    """Videos that can still get a REAL measurement at each horizon before collection_end_utc.

    Horizons are counted from the video's PUBLICATION time (age = now - publishedAt), not from
    discovery. A video discovered at time d with age a is measured at horizon h by the first run
    whose age lies in [h - tol, h + tol]. Here we require the stricter condition that it is at least
    h hours old before the LAST run (end - run interval), i.e. a >= h - (end - interval - d), and that
    it was not already past h + tol when discovered. Ages at discovery come from the database when
    >= 50 real videos exist, otherwise they are assumed uniform over max_query_window_hours (stated).
    new_per_day is an UPPER bound until real runs exist."""
    end = cfg.get('collection_end_utc')
    if not end:
        return {'note': 'collection_end_utc tanimli degil'}
    interval = 24 / cfg['runs_per_day']
    hours_left = max(0.0, (parse_ts(end) - now).total_seconds() / 3600)
    window = float(cfg['max_query_window_hours'])
    tol = cfg['horizon_tolerance_hours']
    ages = sorted(observed_ages) if observed_ages and len(observed_ages) >= 50 else None

    def share(low, high):
        if high <= low:
            return 0.0
        if ages is not None:
            return sum(low <= a <= high for a in ages) / len(ages)
        return max(0.0, min(high, window) - max(low, 0.0)) / window

    out = {'collection_end_utc': end, 'hours_left': round(hours_left, 1),
           'horizon_reference': 'yayin zamani (publishedAt); kesif zamani degil',
           'last_run_margin_hours': interval,
           'age_distribution': 'gozlenen (veritabani)' if ages is not None else f'varsayim: 0-{window:g} saat esit'}
    per_hour = new_per_day / 24
    for h in cfg['horizons_hours']:
        total = 0.0
        for k in range(int(hours_left)):
            usable = hours_left - k - 0.5 - interval   # time from discovery to the last run before the end
            total += per_hour * share(h - usable, h + tol)
        out[f'h{h}'] = {'videos_upper_bound': round(total), 'feasible': total >= 1}
    out['caveat'] = ('Ust sinir: gunluk yeni video ilk calismadan sonra gozlenen degerle, yas dagilimi da gercek '
                     'veriyle guncellenir. order=date ve dolu sayfalar yaslari genclestirir; h72 en belirsiz ufuktur. '
                     'Tamamlanmamis olcum etiket olarak kullanilmaz.')
    return out


def estimate(conn, cfg, now=None):
    """Quota / sample-size estimate to show the user BEFORE any real API run."""
    now = now or utcnow()
    n_queries = sum(len(q) for q in cfg['queries'].values())
    per_run = min(cfg['search_calls_per_run'], n_queries)
    runs = cfg['runs_per_day']
    candidates = per_run * cfg['max_results_per_search']
    observed = conn.execute("SELECT AVG(new_videos) FROM runs WHERE status='ok' AND new_videos > 0").fetchone()[0]
    new_per_run = observed if observed is not None else candidates  # upper bound until real runs exist
    batches = math.ceil(new_per_run / 50)
    tracking = math.ceil(new_per_run * len(cfg['horizons_hours']) / 50)  # one call per horizon batch, upper bound
    units_per_run = batches * 2 + tracking   # videos.list + channels.list + horizon videos.list
    refresh_per_day = math.ceil(new_per_run * runs / 50) if cfg['refresh_metadata'] else 0
    units_per_day = units_per_run * runs + refresh_per_day
    return {
        'method': 'search.list(order=date, videoDuration=short, publishedAfter/Before window) -> videos.list(snippet,'
                  'contentDetails,statistics,status) -> channels.list(statistics) -> fixed-horizon videos.list(statistics,status)',
        'runs_per_day': runs, 'search_calls_per_run': per_run, 'search_calls_per_day': per_run * runs,
        'search_bucket_limit': cfg['daily_search_call_budget'], 'search_bucket_ok': per_run * runs <= cfg['daily_search_call_budget'],
        'candidates_per_run_upper': candidates,
        'new_videos_per_run_basis': 'observed' if observed is not None else 'upper_bound_no_real_runs_yet',
        'new_videos_per_day_estimate': round(new_per_run * runs),
        'unit_calls_per_day_estimate': units_per_day, 'unit_budget': cfg['daily_unit_budget'],
        'unit_budget_ok': units_per_day <= cfg['daily_unit_budget'],
        'unit_breakdown_per_day': {'videos_list_new': batches * runs, 'channels_list_new': batches * runs,
                                   'videos_list_horizons_upper': tracking * runs, 'metadata_refresh': refresh_per_day},
        'measurable_by_collection_end': horizon_feasibility(
            cfg, now, new_per_run * runs,
            [r[0] for r in conn.execute('SELECT age_at_discovery_hours FROM videos')]),
        'compliance_mode': cfg['compliance']['mode'],
        'derived_metrics_allowed': derived_metrics_allowed(cfg),
        'real_api_runs_approved': cfg['compliance']['real_api_runs_approved'],
        'note': 'Ust sinir tahminidir; gercek yeni video sayisi tekrarlar ve filtrelerle dusuktur.',
    }


class RunLock:
    """Prevents two scheduled runs from overlapping (stale locks older than stale_hours are replaced)."""

    def __init__(self, path, stale_hours=3):
        self.path, self.stale = Path(path), stale_hours * 3600

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.time() - self.path.stat().st_mtime < self.stale:
                raise RuntimeError('Baska bir toplayici calismasi suruyor (kilit dosyasi mevcut).') from None
            LOG.warning('Eski kilit dosyasi devralindi.')
            fd = os.open(self.path, os.O_WRONLY | os.O_TRUNC)
        with os.fdopen(fd, 'w') as stream:
            stream.write(f'{os.getpid()} {iso(utcnow())}')
        return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)
        return False


def run(cfg, conn, client, now=None):
    now = now or utcnow()
    run_id = now.strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:6]
    conn.execute('INSERT INTO runs(run_id, started_at, status, code_version, config_sha256) VALUES (?,?,?,?,?)',
                 (run_id, iso(now), 'running', code_version(), config_sha(cfg)))
    conn.commit()
    summary = {'run_id': run_id, 'discovered': 0, 'new_videos': 0, 'snapshots': 0, 'refreshed': 0,
               'removed': 0, 'purged_rows': 0}
    status, error = 'ok', None
    try:
        summary['purged_rows'] = purge(conn, cfg, now)
        if collection_ended(cfg, now):
            status = 'collection_ended'   # no API call; retention purge above still enforced
        else:
            collector = Collector(conn, client, cfg, run_id, now)
            # Fixed-horizon measurements first: they are time-critical and cheap.
            summary['snapshots'], removed = collector.track()
            summary['refreshed'], removed_refresh = collector.refresh()
            summary['removed'] = removed + removed_refresh
            found = collector.discover()
            summary['discovered'] = len(found)
            summary['new_videos'] = collector.register(found)
    except QuotaExceeded as exc:
        status, error = 'quota_stopped', str(exc)
    except Exception as exc:
        status, error = 'error', f'{type(exc).__name__}: {exc}'
        raise
    finally:
        quality = quality_report(conn, cfg, now)
        conn.execute('UPDATE runs SET finished_at=?, status=?, discovered=?, new_videos=?, snapshots=?, purged_rows=?, '
                     'refreshed=?, removed=?, error=?, quality_json=? WHERE run_id=?',
                     (iso(utcnow()), status, summary['discovered'], summary['new_videos'], summary['snapshots'],
                      summary['purged_rows'], summary['refreshed'], summary['removed'], error,
                      json.dumps(quality), run_id))
        conn.commit()
        LOG.info('run %s status=%s new=%d snapshots=%d refreshed=%d removed=%d purged=%d issues=%s',
                 run_id, status, summary['new_videos'], summary['snapshots'], summary['refreshed'],
                 summary['removed'], summary['purged_rows'], quality['issues'])
    summary['status'], summary['error'], summary['quality_issues'] = status, error, quality['issues']
    summary['run_report'] = run_report(conn, run_id)
    return summary


def run_report(conn, run_id):
    """Per-run facts for the user: unique videos, duplicate rates, topic mix, real quota use, errors."""
    hits = conn.execute('SELECT COALESCE(SUM(returned),0) FROM query_log WHERE run_id=?', (run_id,)).fetchone()[0]
    row = conn.execute('SELECT discovered, new_videos, status, error FROM runs WHERE run_id=?', (run_id,)).fetchone()
    discovered, new = (row[0] or 0, row[1] or 0) if row else (0, 0)
    calls = conn.execute('SELECT endpoint, COUNT(*), SUM(cost), SUM(1-ok) FROM api_calls WHERE run_id=? GROUP BY endpoint',
                         (run_id,)).fetchall()
    return {
        'search_hits_total': int(hits), 'unique_ids_this_run': int(discovered),
        'cross_query_duplicate_rate': round(1 - discovered / hits, 4) if hits else None,
        'new_videos_stored': int(new),
        'not_stored_known_or_filtered': int(discovered - new),
        'topic_distribution_new': dict(conn.execute('SELECT topic, COUNT(*) FROM videos WHERE run_id=? GROUP BY topic',
                                                    (run_id,)).fetchall()),
        'queries_searched': [f'{t}: {q}' for t, q in conn.execute(
            'SELECT topic, query FROM query_log WHERE run_id=?', (run_id,))],
        'api_calls': {e: {'calls': n, 'quota_cost': c, 'failed': f} for e, n, c, f in calls},
        'quota_cost_total': sum(c for _, _, c, _ in calls),
        'status': row[2] if row else None, 'error': row[3] if row else None,
    }


def status_report(conn, cfg, now=None):
    now = now or utcnow()
    day = quota_day(now)
    used = dict(conn.execute('SELECT bucket, SUM(cost) FROM api_calls WHERE quota_day=? GROUP BY bucket', (day,)).fetchall())
    counts = dict(conn.execute('SELECT horizon, COUNT(*) FROM video_snapshots GROUP BY horizon').fetchall())
    expiry = source_expiry(conn, cfg)
    return {'quota_day_pt': day, 'search_calls_used': used.get(SEARCH_BUCKET, 0),
            'search_call_budget': cfg['daily_search_call_budget'], 'units_used': used.get(UNIT_BUCKET, 0),
            'unit_budget': cfg['daily_unit_budget'], 'compliance_mode': cfg['compliance']['mode'],
            'videos': conn.execute('SELECT COUNT(*) FROM videos').fetchone()[0],
            'snapshots_by_horizon': counts,
            'removed_videos': conn.execute('SELECT COUNT(*) FROM removed_videos').fetchone()[0],
            'derived_artifacts': conn.execute('SELECT COUNT(*) FROM derived_artifacts').fetchone()[0],
            'earliest_required_deletion': iso(expiry) if expiry else None,
            'last_runs': [dict(zip(('run_id', 'status', 'new_videos', 'snapshots', 'error'), r)) for r in conn.execute(
                'SELECT run_id, status, new_videos, snapshots, error FROM runs ORDER BY started_at DESC LIMIT 5')]}


def setup_logging(cfg):
    path = ROOT / cfg.get('log_file', 'logs/collector.log')
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=5, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)


def main():
    parser = argparse.ArgumentParser(description='Prospektif YouTube Shorts veri toplayici')
    parser.add_argument('command', choices=['run', 'status', 'purge', 'export', 'plan', 'quality'])
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--db', type=Path, default=DB)
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
    except (ValueError, KeyError) as exc:
        print('HATA (config):', exc, file=sys.stderr)
        sys.exit(2)
    setup_logging(cfg)
    conn = connect(args.db)
    try:
        if args.command == 'run':
            client = None if collection_ended(cfg, utcnow()) else real_client(cfg)
            with RunLock(args.db.with_suffix('.lock')):
                summary = run(cfg, conn, client)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            if summary['status'] not in ('ok', 'collection_ended'):
                sys.exit(3)
        elif args.command == 'status':
            print(json.dumps(status_report(conn, cfg), ensure_ascii=False, indent=2))
        elif args.command == 'quality':
            print(json.dumps(quality_report(conn, cfg), ensure_ascii=False, indent=2))
        elif args.command == 'purge':
            print('Silinen satir/dosya:', purge(conn, cfg, utcnow()))
        elif args.command == 'export':
            print(json.dumps(export(conn, cfg=cfg), ensure_ascii=False, indent=2))
        elif args.command == 'plan':
            collector = Collector(conn, None, cfg, 'plan', utcnow())
            print(json.dumps({'collection_ended': collection_ended(cfg, utcnow()),
                              'queries_next_run': [f'{t}: {q}' for t, q, _ in collector.due_queries()],
                              'due_snapshots': len(collector.due_snapshots()),
                              'due_refresh': len(collector.refresh_due()),
                              'estimate': estimate(conn, cfg)}, ensure_ascii=False, indent=2))
    except (ValueError, RuntimeError) as exc:
        print('HATA:', exc, file=sys.stderr)
        sys.exit(2)
    finally:
        conn.close()


if __name__ == '__main__':
    main()
