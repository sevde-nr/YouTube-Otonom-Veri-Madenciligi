"""Data inventory + policy compliance report (read-only, quality-level only).

For every data source: what it is, records, columns, missing values, duplicates, date range, retention expiry,
intended use and which uses the current policy allows. NO derived metric (distribution, correlation, growth,
label) is computed from YouTube API data here: those are 'derived' uses, blocked while
config/data_sources.json policy.derived_metrics_allowed is false (YouTube API Developer Policies III.E.4.h).

Expired legacy files are not opened at all (blocked for every purpose); only their size/date and the counts
recorded in the 2026-12-15 audit (docs/VERI_POLITIKASI_VE_ENVANTER.md) are listed.
The collector database is opened strictly read-only (sqlite mode=ro); it is never modified.

  python src/32_dm_inventory.py            -> outputs/dm_report/inventory.json + inventory.md
"""
from __future__ import annotations

import csv
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data_sources import DataSourceError, derived_allowed, load_registry, require_usable  # noqa: E402

OUT = ROOT / 'outputs' / 'dm_report'
COLLECTOR_DB = ROOT / 'data' / 'prospective' / 'collector.sqlite'
COLLECTOR_CFG = ROOT / 'config' / 'collector.json'
UPLOAD_INDEX = ROOT / 'outputs' / 'automation' / 'uploads_index.json'
OWN_SNAPSHOTS = ROOT / 'outputs' / 'youtube_own_snapshots' / 'channel_snapshots_v2.csv'
RESEARCH = ROOT / 'outputs' / 'automation' / 'research.json'
# counts from the 2026-12-15 audit (files are blocked: not re-opened)
LEGACY_AUDIT = {'data/raw/youtube_dataset_all_raw.csv': '5.907 video, toplama 2026-10-06..10-10',
                'data/snapshots/video_growth_analysis_2026-10-17.csv': 'olcum 2026-10-16'}
HORIZON_HOURS = {'t0': 0, 'h24': 24, 'h48': 48, 'h72': 72, 'h168': 168}

PURPOSE_MATRIX = [
    # (purpose, needs derived permission, explanation)
    ('Kayit sayisi, eksik deger, tekrar, tarih araligi (kalite kontrol)', False, 'quality_check'),
    ('Ham kaydi gosterme / kimlik yenileme', False, 'raw_display / refresh_ids'),
    ('Dagilim, korelasyon, EDA grafikleri (toplulastirilmis metrik)', True, 'derived'),
    ('Buyume orani, viral etiketi, hedef degisken', True, 'derived'),
    ('Model egitimi / hiperparametre secimi / degerlendirme', True, 'derived'),
    ('Konu kesfi, strateji, karar motoru onceligi', True, 'derived'),
]


def _iso(ts):
    if ts in (None, ''):
        return None
    try:
        return datetime.fromisoformat(str(ts).replace('Z', '+00:00'))
    except ValueError:
        return None


def _range(values):
    ts = [t for t in (_iso(v) for v in values) if t is not None]
    return [min(ts).isoformat(), max(ts).isoformat()] if ts else [None, None]


def policy_status(registry=None):
    reg = registry if registry is not None else load_registry()
    allowed = derived_allowed(reg)
    return {'derived_metrics_allowed': allowed,
            'matrix': [{'islem': name, 'izinli': (not needs) or allowed, 'amac': purpose,
                        'gereken_izin': None if (not needs) or allowed else
                        'YouTube derived-metrics ek politikasi (III.L) kabulu VEYA lisansi uygun ucuncu taraf veri seti'}
                       for name, needs, purpose in PURPOSE_MATRIX]}


def legacy_sources(root=ROOT, registry=None):
    reg = registry if registry is not None else load_registry()
    out = []
    for path in sorted(p for p in (root / 'data').rglob('*') if p.is_file()):
        rel = path.relative_to(root).as_posix()
        rule = next((r for r in reg.get('blocked', []) if fnmatch(rel, r['pattern'])), None)
        if rule is None:
            continue
        out.append({'path': rel, 'status': rule['status'], 'bytes': path.stat().st_size,
                    'modified_utc': datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec='seconds'),
                    'audit_note': LEGACY_AUDIT.get(rel), 'reason': rule['reason'],
                    'allowed_uses': [], 'content_read': False})
    return out


def csv_quality(path, key='video_id', time_cols=('published_at', 'collected_at'), purpose='quality_check', registry=None):
    """Quality statistics only (counts, missing, duplicates, ranges). Refused by the data gate if not permitted."""
    require_usable(path, purpose, registry=registry)
    with open(path, newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        cols = reader.fieldnames or []
        missing = {c: 0 for c in cols}
        keys, dup, n = set(), 0, 0
        times = {c: [] for c in time_cols if c in cols}
        for row in reader:
            n += 1
            for c in cols:
                if row.get(c) in (None, ''):
                    missing[c] += 1
            k = row.get(key)
            if k in keys:
                dup += 1
            keys.add(k)
            for c in times:
                times[c].append(row.get(c))
    return {'rows': n, 'columns': cols, 'n_columns': len(cols), 'missing': {c: v for c, v in missing.items() if v},
            'missing_ratio_max': round(max(missing.values()) / n, 4) if n and missing else 0.0,
            'duplicate_keys': dup, 'unique_keys': len(keys), 'ranges': {c: _range(v) for c, v in times.items()}}


def collector_quality(db=COLLECTOR_DB, cfg_path=COLLECTOR_CFG, now=None):
    """Read-only view of the prospective collector database (never written)."""
    if not Path(db).is_file():
        return {'present': False}
    now = now or datetime.now(timezone.utc)
    conn = sqlite3.connect(f'file:{Path(db).as_posix()}?mode=ro', uri=True)
    try:
        q = lambda sql, *a: conn.execute(sql, a).fetchall()  # noqa: E731
        tables = {}
        for (name,) in q("select name from sqlite_master where type='table' and name not like 'sqlite_%'"):
            cols = [r[1] for r in q(f'pragma table_info("{name}")')]
            tables[name] = {'rows': q(f'select count(*) from "{name}"')[0][0], 'columns': cols}
        out = {'present': True, 'tables': tables}
        if 'videos' in tables:
            cols = tables['videos']['columns']
            n = tables['videos']['rows']
            out['videos'] = {
                'rows': n, 'distinct_video_ids': q('select count(distinct video_id) from videos')[0][0],
                'distinct_channels': q('select count(distinct channel_id) from videos')[0][0],
                'published_range': list(q('select min(published_at), max(published_at) from videos')[0]),
                'discovered_range': list(q('select min(discovered_at), max(discovered_at) from videos')[0]),
                'missing': {c: m for c in cols if (m := q(f'select count(*) from videos where "{c}" is null or "{c}" = \'\'')[0][0])},
                'per_query_topic_counts': dict(q('select topic, count(*) from videos group by topic order by topic')),
            }
        if 'video_snapshots' in tables:
            hz = {}
            for h, status, cnt, lo, hi in q('select horizon, status, count(*), min(measured_at), max(measured_at) '
                                             'from video_snapshots group by horizon, status'):
                hz.setdefault(h, {})[status] = {'count': cnt, 'measured_range': [lo, hi]}
            out['horizons'] = hz
            out['duplicate_video_horizon'] = q('select count(*) from (select video_id, horizon, count(*) c from '
                                               'video_snapshots group by video_id, horizon having c > 1)')[0][0]
            # which horizons can still be measured for any video before collection ends (18 Dec 23:59 TSI)
            end = datetime(2026, 12, 18, 20, 59, tzinfo=timezone.utc)
            pubs = [_iso(r[0]) for r in q('select published_at from videos')]
            out['horizon_reachable_by_collection_end'] = {
                h: sum(1 for p in pubs if p and p + timedelta(hours=hrs) <= end) for h, hrs in HORIZON_HOURS.items()}
        if 'runs' in tables:
            runs = q('select started_at, status from runs order by started_at')
            starts = [_iso(r[0]) for r in runs]
            gaps = [round((b - a).total_seconds() / 3600, 1) for a, b in zip(starts, starts[1:]) if a and b]
            out['runs'] = {'count': len(runs), 'statuses': sorted({r[1] for r in runs}), 'first': runs[0][0] if runs else None,
                           'last': runs[-1][0] if runs else None, 'gaps_hours': gaps}
            last_q = q('select quality_json from runs order by started_at desc limit 1')
            try:
                out['last_run_quality'] = json.loads(last_q[0][0]) if last_q and last_q[0][0] else None
            except ValueError:
                out['last_run_quality'] = None
        cfg = json.loads(Path(cfg_path).read_text(encoding='utf-8')) if Path(cfg_path).is_file() else {}
        comp = cfg.get('compliance', {})
        out['compliance'] = {'mode': comp.get('mode'), 'real_api_runs_approved': comp.get('real_api_runs_approved'),
                             'retention': 'istatistik ve metadata en fazla 30 gun (strict_30d); her calismada temizlenir'}
        out['allowed_uses'] = ['quality_check'] + (['derived'] if derived_allowed() else [])
        return out
    finally:
        conn.close()


def own_channel(index_path=UPLOAD_INDEX, snapshots=OWN_SNAPSHOTS):
    out = {'kind': 'authorized_own_channel_oauth'}
    if Path(index_path).is_file():
        idx = json.loads(Path(index_path).read_text(encoding='utf-8'))
        recs = list(idx.values())
        out['uploads'] = {'count': len(recs), 'modes': sorted({r.get('mode') for r in recs}),
                          'privacy': sorted({r.get('privacy') or (r.get('api_verification') or {}).get('privacy') for r in recs} - {None}),
                          'uploaded_range': _range([r.get('uploaded_at') for r in recs]),
                          'performance_signal_true': sum(1 for r in recs if r.get('performance_signal') is True)}
    if Path(snapshots).is_file():
        out['snapshots'] = csv_quality(snapshots, key='video_id', time_cols=('snapshot_at_utc', 'published_at'))
    out['note'] = ('Tum yuklemeler PRIVATE: izleyici yok, izlenme/begeni 0 bir icerik sonucu DEGILDIR; etiket olarak '
                   'kullanilmaz. Kendi kanal geri bildirimi config/decision.json own_channel_feedback_allowed=false.')
    return out


def build(root=ROOT, now=None, registry=None):
    now = now or datetime.now(timezone.utc)
    reg = registry if registry is not None else load_registry()
    sources = []
    for src in reg.get('sources', []):
        path = root / src['path']
        entry = {'path': src['path'], 'kind': src.get('kind'), 'expires_at': src.get('expires_at'),
                 'allowed_purposes': src.get('allowed_purposes'), 'derived_use_allowed': src.get('derived_use_allowed', False)}
        try:
            entry['quality'] = csv_quality(path, registry=reg) if path.is_file() else {'present': False}
        except DataSourceError as exc:
            entry['quality'] = {'refused': str(exc)}
        sources.append(entry)
    research = None
    if RESEARCH.is_file():
        research = {'path': RESEARCH.relative_to(ROOT).as_posix(), 'bytes': RESEARCH.stat().st_size,
                    'expires_note': 'canli API 2026-11-24 tarihli; 2026-12-24 oncesi silinmeli veya yenilenmeli (kullanici karari)'}
    return {
        'created_at_utc': now.isoformat(timespec='seconds'),
        'policy': policy_status(reg),
        'legacy_blocked': legacy_sources(root, reg),
        'registered_sources': sources,
        'prospective_collector': collector_quality(),
        'own_channel': own_channel(),
        'research_cache': research,
        'conclusion': conclusion(reg),
    }


def conclusion(reg):
    if derived_allowed(reg):
        return 'Turetilmis kullanim izinli: EDA ve model egitimi gercek prospective veriyle calistirilabilir.'
    return ('Gercek YouTube API verisiyle EDA/etiket/model egitimi ENGELLI (derived_metrics_allowed=false). Yapilabilenler: '
            'kalite kontrol sayimlari, sentetik veriyle yontem gelistirme ve dogrulama, kod/kapilarin hazirlanmasi. '
            'Acmak icin: (a) YouTube derived-metrics ek politikasi kabulu, ya da (b) lisansi model egitimine izin veren '
            'ucuncu taraf veri seti (kullanici onayi + lisans kontrolu sonrasi kayit).')


def to_markdown(rep):
    L = [f"# Veri envanteri ve politika uygunlugu ({rep['created_at_utc']})", '', '## Politika', '',
         f"derived_metrics_allowed = **{rep['policy']['derived_metrics_allowed']}**", '',
         '| Islem | Izinli | Gereken izin |', '|---|---|---|']
    for m in rep['policy']['matrix']:
        L.append(f"| {m['islem']} | {'EVET' if m['izinli'] else 'HAYIR'} | {m['gereken_izin'] or '-'} |")
    L += ['', '## Suresi gecmis eski veri (icerik okunmadi)', '', '| Dosya | Durum | Boyut | Not |', '|---|---|---|---|']
    for s in rep['legacy_blocked']:
        L.append(f"| {s['path']} | {s['status']} | {s['bytes']:,} B | {s['audit_note'] or ''} |")
    L += ['', '## Kayitli aktif kaynaklar', '']
    for s in rep['registered_sources']:
        q = s['quality']
        L.append(f"- **{s['path']}** ({s['kind']}), son kullanma {s['expires_at']}, izinli: {s['allowed_purposes']}, "
                 f"turetilmis: {s['derived_use_allowed']}")
        if 'rows' in q:
            L.append(f"  - {q['rows']} satir, {q['n_columns']} sutun, tekrar anahtar {q['duplicate_keys']}, "
                     f"en yuksek eksik orani {q['missing_ratio_max']}, eksik: {q['missing']}, tarih: {q['ranges']}")
        else:
            L.append(f'  - {q}')
    c = rep['prospective_collector']
    L += ['', '## Prospective toplayici (salt okunur)', '']
    if c.get('present'):
        v = c.get('videos', {})
        L.append(f"- Tablolar: " + ', '.join(f"{k} {t['rows']}" for k, t in c['tables'].items()))
        L.append(f"- Videolar: {v.get('rows')} (tekil {v.get('distinct_video_ids')}), kanal {v.get('distinct_channels')}, "
                 f"yayin {v.get('published_range')}, eksik: {v.get('missing')}")
        L.append(f"- Sorgu konusu sayilari (orneklem tasarimi, analiz degil): {v.get('per_query_topic_counts')}")
        L.append(f"- Ufuk olcumleri: {json.dumps(c.get('horizons'), ensure_ascii=False)}")
        L.append(f"- Ayni video+ufuk tekrari: {c.get('duplicate_video_horizon')}")
        L.append(f"- Toplama bitisine (18 Ara 23:59 TSI) kadar teorik olarak olculebilir ufuk sayisi: "
                 f"{c.get('horizon_reachable_by_collection_end')}")
        L.append(f"- Calismalar: {c.get('runs')}")
        L.append(f"- Uyum: {c.get('compliance')}; izinli kullanim: {c.get('allowed_uses')}")
    else:
        L.append('- yok')
    o = rep['own_channel']
    L += ['', '## Kendi kanal (OAuth, yetkili veri)', '', f"- Yuklemeler: {o.get('uploads')}",
          f"- Anlik goruntu: {(o.get('snapshots') or {}).get('rows')} satir", f"- {o['note']}"]
    if rep.get('research_cache'):
        L += ['', f"- Arastirma onbellegi: {rep['research_cache']}"]
    L += ['', '## Sonuc', '', rep['conclusion'], '']
    return '\n'.join(L)


def main():
    rep = build()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in (('inventory.json', json.dumps(rep, indent=2, ensure_ascii=False)), ('inventory.md', to_markdown(rep))):
        tmp = OUT / (name + '.tmp')
        tmp.write_text(text, encoding='utf-8')
        tmp.replace(OUT / name)
    print(to_markdown(rep))
    print('Rapor:', OUT / 'inventory.md')


if __name__ == '__main__':
    main()
