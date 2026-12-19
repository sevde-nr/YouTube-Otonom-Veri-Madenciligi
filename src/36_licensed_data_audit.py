"""Third-party licensed datasets: provenance check + structural audit + suitability report (quality level only).

Reads only the registered files under data/licensed/<source>/ through the data-source gate with purpose
'quality_check'. It verifies size/SHA256 against the SOURCE.json manifest written at download time, then
reports columns, dtypes, record counts, date ranges, missing values, duplicates, whether short-form videos can
be separated, which performance horizons (h24/h48/h72/h168) can be built, which pre-publication features exist,
which production decisions (topic, duration, format, publish time) are learnable, and the licence / collection
method / YouTube API policy assessment. It never computes targets, labels or model results: training stays
disabled until config/data_sources.json allows 'derived' for the source after review.

  python src/36_licensed_data_audit.py   -> outputs/dm_report/licensed_audit.json + licensed_audit.md
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data_sources import load_registry, require_usable  # noqa: E402

LICENSED = ROOT / 'data' / 'licensed'
OUT = ROOT / 'outputs' / 'dm_report'
DAY_COL = re.compile(r'^day(\d+)$')

# What each source is, as verified from its publisher page / collector source code on 2026-12-17.
PROFILES = {
    'zenodo_14602718': {
        'file': 'videos_labeled.csv', 'key': 'video_id', 'duration': 'duration',
        'collection': ('Ucuncu kisi (Aarhus Univ., G. Sloth) YouTube Data API v3 ile topladi (kaynak kod: data_fetcher/'
                       'youtube_api.py). Kanal listesi df_channels_shuffled.tsv (YouNiverse dosya adiyla uyumlu; dogrulanmadi); her gun bir onceki gun (UTC tarihi) yayinlanan '
                       'videolar eklenir, izlenme her gun bir kez (zamanlayici 10:59) okunur, 30 gun izlenir. '
                       '60 sn ve alti videolar kodda filtreleniyor (filter_duration(60)).'),
        'first_observation_age_hours': [11, 35],
        'pre_publication_features': ['title', 'category', 'duration', 'subscribers (kanal, toplama ani)',
                                     'thumbnail etiketleri (question/text/faces/arrows/monochrony/juxtaposition/cliffhanger/conflict; zero-shot model ciktisi)'],
        'never_features': ['day0..day19', 'view_timeseries'],
    },
    'hf_sushan98_cc15k': {
        'file': 'metadata.csv', 'key': 'video_id', 'duration': 'duration_seconds',
        'collection': ('Ucuncu kisi; collector.py (HF deposunda) API anahtari yoksa YouTube un resmi olmayan ic arama '
                       'ucunu (youtubei/v1/search, CC filtresi) kaziyor; upload_date "N yil/ay once" metninden sabit '
                       '2026-10-11 tarihine gore hesaplaniyor (gunlerin %99,2 si ayin 11 i). Izlenme metinden ayristirilmis, '
                       'olcum zamani kayitli degil. Kategori YouTube kategorisi degil, arama sorgusu grubu (20 x 730). '
                       'Resmi olmayan uctan kazima YouTube Hizmet Sartlarina aykiri olabilir.'),
        'first_observation_age_hours': None,
        'pre_publication_features': ['title', 'description (ilk 500)', 'tags', 'duration_seconds', 'language',
                                     'category (arama grubu)'],
        'never_features': ['view_count'],
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def provenance(src_dir: Path, profile: dict) -> dict:
    manifest = json.loads((src_dir / 'SOURCE.json').read_text(encoding='utf-8'))
    path = src_dir / profile['file']
    actual = {'bytes': path.stat().st_size, 'sha256': sha256(path)}
    ok = actual['bytes'] == manifest['bytes'] and actual['sha256'] == manifest['sha256']
    return {'manifest': manifest, 'actual': actual, 'integrity_ok': ok}


def structure(df: pd.DataFrame, key: str) -> dict:
    miss = df.isna().sum()
    return {
        'rows': int(len(df)), 'columns': int(df.shape[1]),
        'dtypes': {c: str(t) for c, t in df.dtypes.items()},
        'missing': {c: int(v) for c, v in miss.items() if v},
        'all_missing_columns': [c for c, v in miss.items() if v == len(df)],
        'duplicate_key_rows': int(df[key].duplicated().sum()),
        'unique_keys': int(df[key].nunique()),
        'exact_duplicate_rows': int(df.drop(columns=[c for c in df.columns if c.startswith('Unnamed')]).duplicated().sum()),
    }


def short_form(df: pd.DataFrame, col: str) -> dict:
    d = pd.to_numeric(df[col], errors='coerce')
    return {'duration_min_s': float(d.min()), 'duration_max_s': float(d.max()), 'missing': int(d.isna().sum()),
            'le_60s': int((d <= 60).sum()), 'le_180s': int((d <= 180).sum()),
            'note': ('YouTube Shorts kimligi (dikey/Shorts bayragi) veri setinde yok; yalniz sureye gore kisa video '
                     'alt kumesi ayrilabilir. 2024-10 sonrasi Shorts en fazla 180 sn olabilir; <=180 sn normal video da olabilir.')}


def horizons(df: pd.DataFrame, profile: dict) -> dict:
    days = sorted((int(m.group(1)), c) for c in df.columns if (m := DAY_COL.match(c)))
    if not days:
        return {'measurement_time_known': False, 'time_series': False,
                'h24': 'olusturulamaz', 'h48': 'olusturulamaz', 'h72': 'olusturulamaz', 'h168': 'olusturulamaz',
                'reason': ('Tek izlenme anlik goruntusu, olcum zamani bilinmiyor; yayin tarihi gun hassasiyetinde degil. '
                           'Kullanici kurali: olcum tarihi tahmin edilmez, yas normalizasyonu yapilmaz.')}
    cols = [c for _, c in days]
    v = df[cols].to_numpy(dtype=float)
    lo, hi = profile['first_observation_age_hours']
    approx = {k: (lo + 24 * k, hi + 24 * k) for k, _ in days}

    def nearest(h):
        k = min(approx, key=lambda i: abs(sum(approx[i]) / 2 - h))
        a, b = approx[k]
        exact = 'yaklasik' if a <= h <= b else 'yaklasik (aralik disi)'
        return f'day{k} (yayin sonrasi ~{a}-{b} sa; {exact}, kesin saat yok)'

    return {'measurement_time_known': False, 'time_series': True, 'days': [k for k, _ in days],
            'first_observation_age_hours': [lo, hi],
            'h24': nearest(24), 'h48': nearest(48), 'h72': nearest(72), 'h168': nearest(168),
            'nonmonotonic_rows': int((np.diff(v, axis=1) < 0).any(axis=1).sum()),
            'zero_first_day_rows': int((v[:, 0] == 0).sum()),
            'publish_timestamp_in_data': False,
            'temporal_split_possible': False,
            'temporal_split_note': ('Toplama/yayin tarihi CSV de yok: gercek zamansal bolme yapilamaz. Satir sirasi toplama '
                                    'sirasini yansitiyor olabilir (dogrulanmadi); yalniz duyarlilik kontrolu olarak kullanilabilir. '
                                    'Ana dogrulama kanal bazli gruplu bolme olur.'),
            'reason': ('Yayin zamani CSV de yok. Toplayici kodu "dunku (UTC) videolari ertesi gun 10:59 da ilk kez olc" '
                       'mantiginda; sunucu saat dilimi ve DATE_TARGET in hesaplanma ani bilinmedigi icin ~11-35 sa araligi '
                       'DOGRULANMAMIS bir kod okumasidir. Her video ayni yontemle olculdugu icin "ilk olcum + k gun" hedefi '
                       'kendi icinde tutarli; kesin h24/h48/h72/h168 DEGILDIR ve raporda boyle adlandirilir.')}


def date_quality(df: pd.DataFrame) -> dict:
    out = {}
    for c in df.columns:
        if 'date' in c.lower() or 'published' in c.lower():
            t = pd.to_datetime(df[c].astype(str), errors='coerce', format='mixed')
            dom = t.dt.day.value_counts(normalize=True)
            out[c] = {'min': str(t.min().date()) if t.notna().any() else None, 'max': str(t.max().date()) if t.notna().any() else None,
                      'unparsed': int(t.isna().sum()), 'distinct': int(t.nunique()),
                      'top_day_of_month_share': round(float(dom.iloc[0]), 3) if len(dom) else None,
                      'granularity_suspect': bool(len(dom) and dom.iloc[0] > 0.5)}
    return out


def decisions(profile_name: str, df: pd.DataFrame, hz: dict) -> list[dict]:
    has_ts = hz.get('time_series', False)
    return [
        {'decision': 'konu', 'learnable': bool(has_ts),
         'how': 'YouTube kategorisi + baslik' if profile_name.startswith('zenodo') else 'arama grubu (dengeli ornekleme, dogal dagilim degil)',
         'limit': 'Bizim 6 konu ile birebir eslesmez; kategori eslemesi gerekir.'},
        {'decision': 'sure', 'learnable': bool(has_ts),
         'how': 'duration', 'limit': 'Zenodo da <=60 sn yok; Shorts suresi icin dis tahmin olur (genelleme riski).'},
        {'decision': 'format', 'learnable': False, 'how': '-',
         'limit': 'Dikey/yatay, sahne/motor/ses bilgisi yok. Kucuk resim etiketleri bizim uretimimizle ayni degil.'},
        {'decision': 'yayin_zamani', 'learnable': False, 'how': '-',
         'limit': 'Yayin saati/gunu veri setinde yok (Zenodo) veya gun hassasiyetinde degil (HF).'},
    ]


def compliance(profile_name: str, manifest: dict) -> dict:
    return {
        'license': manifest.get('license'), 'license_scope': 'Derleme (metadata) icin; video icerigi dahil degil.',
        'collection_method': PROFILES[profile_name]['collection'],
        'youtube_api_policy': ('Belirsiz: veri ucuncu kisinin YouTube API istemcisiyle toplanmis ve istatistik (izlenme, '
                               'abone) icerir. YouTube API Gelistirici Politikalari saklama/turetilmis metrik kurallari asil '
                               'API istemcisini baglar; yeniden dagitimin bu kurallara uygun yapildigi dogrulanamadi. '
                               'CC BY bu belirsizligi gidermez.'),
        'training_permission': 'KAPALI (data_sources.json: yalniz quality_check). Kullanici karari gerekir.',
    }


def audit_source(name: str, root: Path = ROOT, registry=None) -> dict:
    profile = PROFILES[name]
    src_dir = root / 'data' / 'licensed' / name
    path = src_dir / profile['file']
    require_usable(path, 'quality_check', registry=registry, root=root)
    prov = provenance(src_dir, profile)
    if not prov['integrity_ok']:
        return {'source': name, 'provenance': prov, 'error': 'SHA256/boyut manifestle uyusmuyor; dosya kullanilmadi.'}
    df = pd.read_csv(path, low_memory=False)
    hz = horizons(df, profile)
    return {
        'source': name, 'provenance': prov, 'structure': structure(df, profile['key']),
        'dates': date_quality(df), 'short_form': short_form(df, profile['duration']),
        'horizons': hz, 'pre_publication_features': profile['pre_publication_features'],
        'post_publication_never_features': profile['never_features'],
        'learnable_decisions': decisions(name, df, hz), 'compliance': compliance(name, prov['manifest']),
        'channels': int(df[[c for c in df.columns if 'channel' in c.lower()][0]].nunique()),
    }


def build(root: Path = ROOT, registry=None) -> dict:
    reg = registry if registry is not None else load_registry()
    present = [n for n in PROFILES if (root / 'data' / 'licensed' / n / 'SOURCE.json').is_file()]
    return {'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'policy_derived_metrics_allowed': bool(reg.get('policy', {}).get('derived_metrics_allowed')),
            'merge_recommended': False,
            'merge_note': ('Birlestirilmez: hedefler uyumsuz (Zenodo: gunluk zaman serisi; HF: olcum zamani bilinmeyen tek '
                           'anlik goruntu), kategori sistemleri farkli, ortak video yok varsayilmaz.'),
            'sources': [audit_source(n, root, reg) for n in present]}


def to_markdown(rep: dict) -> str:
    L = ['# Lisansli veri setleri denetimi', '', f"Olusturma: {rep['created_at']}. Yalniz kalite duzeyi; hedef/model yok.", '']
    for s in rep['sources']:
        m = s['provenance']['manifest']
        L += [f"## {s['source']}", '', f"- Kaynak: {m.get('url')}", f"- Lisans: {m.get('license')}",
              f"- Indirme: {m.get('downloaded_at')} | {m.get('bytes')} bayt | SHA256 {m.get('sha256')} | butunluk {'OK' if s['provenance']['integrity_ok'] else 'HATA'}"]
        if 'error' in s:
            L += [f"- HATA: {s['error']}", '']
            continue
        st, sf, hz = s['structure'], s['short_form'], s['horizons']
        L += [f"- Kayit {st['rows']}, sutun {st['columns']}, benzersiz video {st['unique_keys']}, tekrar eden kimlik {st['duplicate_key_rows']}, birebir tekrar {st['exact_duplicate_rows']}, kanal {s['channels']}",
              f"- Eksik: {st['missing'] or 'yok'}",
              f"- Tarih sutunlari: {s['dates'] or 'YOK'}",
              f"- Kisa video: <=60 sn {sf['le_60s']}, <=180 sn {sf['le_180s']} (min {sf['duration_min_s']} sn). {sf['note']}",
              f"- Ufuklar: h24 {hz['h24']}; h48 {hz['h48']}; h72 {hz['h72']}; h168 {hz['h168']}. {hz['reason']}",
              f"- Zamansal bolme: {'mumkun' if hz.get('temporal_split_possible') else 'MUMKUN DEGIL'}. {hz.get('temporal_split_note', '')}",
              f"- Yayin oncesi ozellikler: {', '.join(s['pre_publication_features'])}",
              f"- Asla girdi olmayacaklar: {', '.join(s['post_publication_never_features'])}",
              '- Ogrenilebilir kararlar: ' + '; '.join(f"{d['decision']}={'evet' if d['learnable'] else 'hayir'} ({d['limit']})" for d in s['learnable_decisions']),
              f"- Toplama: {s['compliance']['collection_method']}",
              f"- YouTube API politikasi: {s['compliance']['youtube_api_policy']}",
              f"- Egitim izni: {s['compliance']['training_permission']}", '']
    L += ['## Birlestirme', '', rep['merge_note'], '']
    return '\n'.join(L)


def main():
    rep = build()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'licensed_audit.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    (OUT / 'licensed_audit.md').write_text(to_markdown(rep), encoding='utf-8')
    print(to_markdown(rep))


if __name__ == '__main__':
    main()
