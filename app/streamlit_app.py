"""YouTube Otonom - salt okunur proje paneli (Streamlit).

    streamlit run app/streamlit_app.py

Yalniz mevcut ciktilari GOSTERIR. Video yukleme, veri silme, egitim veya otomasyon baslatma dugmesi YOKTUR;
bu dosya subprocess / ag / dosya yazma kullanmaz. Sentetik ve demo ciktilar etiketlenir; eksik dosya icin
sonuc uydurulmaz. Uretim sirasinda calistirmayin (RAM).
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_data as dd  # noqa: E402

st.set_page_config(page_title='YouTube Otonom - Proje Paneli', layout='wide')
st.title('YouTube Otonom - Proje Paneli')
st.caption('Salt okunur: bu panel yukleme, silme, egitim veya otomasyon baslatma yapmaz. '
           'Veriyi yenilemek icin ilgili komutlari terminalde calistirin.')


@st.cache_data(ttl=60)
def _jobs():
    return dd.jobs()


def _table(rows, **kw):
    if rows:
        st.dataframe(rows, **kw)
    else:
        st.info('Kayit yok.')


def _csv_table(path, limit=200):
    rows = dd.read_csv(path, limit=limit)
    st.markdown(f'**{Path(path).name}**')
    _table(rows)


def _synthetic_banner(item):
    if item.get('synthetic'):
        st.warning('SENTETIK / DEMO cikti: gercek sonuc DEGILDIR; yalniz altyapi sinamasidir.')


tabs = st.tabs(['Genel durum', 'Veri seti ve temizlik', 'EDA', 'Algoritma karsilastirmasi', 'Ogrenen karar motoru',
                'Video galerisi', 'Performans ve geri ogrenme', 'Otomasyon ve sistem'])

show_syn = st.sidebar.checkbox('Sentetik deneyleri de listele', value=False)
exps = dd.experiments(include_synthetic=show_syn)
real = [e for e in exps if e['real_dm']] or exps
names = [e['name'] for e in real]
sel_name = st.sidebar.selectbox('Deney klasoru', names) if names else None
exp = next((e for e in real if e['name'] == sel_name), None)
if exp:
    st.sidebar.caption(f"Kaynak: {exp['data_origin']} | kod {exp['code_version']} | silinme: {exp['expires_at']}")

# ------------------------------------------------------------------ 1 genel
with tabs[0]:
    head = dd.git_head()
    jobs = _jobs()
    up = [j for j in jobs if j['status'] == 'uploaded']
    c = st.columns(4)
    c[0].metric('Yerel commit', (head or {}).get('commit') or '-')
    c[1].metric('Yuklenen video (PRIVATE)', len(up))
    c[2].metric('Basarisiz/durdurulan is', sum(1 for j in jobs if j['status'] not in ('uploaded', 'queued', 'producing')))
    c[3].metric('Karar modu', dd.decision_config().get('learned_mode') or '-')
    st.caption('Akademik deney izni resmi YouTube izni degildir. Gercek veri ciktilari toplayici 30 gun saklama '
               'sinirinda silinmelidir.')
    text = dd.project_status_excerpt()
    if text:
        with st.expander('PROJECT_STATUS.md (ilk bolum)', expanded=False):
            st.markdown(text)

# ------------------------------------------------------------------ 2 veri
with tabs[1]:
    counts = dd.collector_counts()
    st.subheader('Toplayici veritabani (salt okunur satir sayilari)')
    if counts:
        st.json(counts)
    else:
        st.info('collector.sqlite okunamadi (yok veya kilitli).')
    if exp:
        _synthetic_banner(exp)
        eda = dd.read_json(exp['path'] / 'step_eda.json') or {}
        if eda:
            k = st.columns(4)
            k[0].metric('Ham video', eda.get('rows_raw'))
            k[1].metric('Temiz (h24 etiketli)', eda.get('rows_clean'))
            k[2].metric('Kanal', eda.get('channels'))
            k[3].metric('Pozitif orani (>=1000)', eda.get('positive_rate'))
            st.caption(f"Yayin araligi: {eda.get('published_range_utc')} | {eda.get('class_balance_note')}")
        for name in ('cleaning_log.csv', 'class_balance.csv', 'missing_values.csv'):
            p = exp['path'] / 'tables' / name
            if p.is_file():
                _csv_table(p)
    inv = dd.read_text(dd.OUT / 'dm_report' / 'inventory.md')
    if inv:
        with st.expander('Veri envanteri (32_dm_inventory)'):
            st.markdown(inv)
    st.caption('Ekim 2026 eski veri ciktilari (outputs/eda, outputs/figures) 30 gunu astigi icin gosterilmez.')

# ------------------------------------------------------------------ 3 EDA
with tabs[2]:
    if not exp:
        st.info('Deney klasoru yok.')
    else:
        _synthetic_banner(exp)
        figs = dd.figures(exp['path'], 'eda_')
        cols = st.columns(2)
        for i, f in enumerate(figs):
            cols[i % 2].image(str(f), caption=f.name)
        for p in dd.tables(exp['path']):
            if p.name.startswith(('by_', 'spearman')):
                with st.expander(p.name):
                    _table(dd.read_csv(p, limit=200))

# ------------------------------------------------------------------ 4 algoritmalar
with tabs[3]:
    if not exp:
        st.info('Deney klasoru yok.')
    else:
        _synthetic_banner(exp)
        for label, fname in (('Kanal ayrik GroupKFold (test katlari)', 'step_group.json'),
                             ('Zamansal + kanal ayrik test', 'step_temporal.json')):
            step = dd.read_json(exp['path'] / fname)
            st.subheader(label)
            if not step:
                st.info(f'{fname} yok.')
                continue
            st.markdown('Siniflandirma (h24 >= 1000), ortalama ± sd')
            _table(dd.comparison_rows(step, 'classification'))
            st.markdown('Regresyon (log1p h24)')
            _table(dd.comparison_rows(step, 'regression_log'))
            if step.get('verdict'):
                st.json(step['verdict'])
        figs = [f for f in dd.figures(exp['path']) if not f.name.startswith('eda_')]
        cols = st.columns(2)
        for i, f in enumerate(figs):
            cols[i % 2].image(str(f), caption=f.name)

# ------------------------------------------------------------------ 5 karar motoru
with tabs[4]:
    st.json(dd.decision_config())
    if exp:
        card = dd.model_card(exp['path'])
        st.subheader('Model karti')
        if card:
            if not card.get('eligible_for_activation_request'):
                st.warning('Model guvenilirlik kabul testlerini gecmedi: yalniz deneysel kullanim '
                           '(experimental=true, model_reliable=false).')
            st.json(card)
        else:
            st.info('Bu deneyde karar modeli yok.')
    reps = dd.decision_reports()
    st.subheader('Karar raporlari')
    _table([{k: r[k] for k in ('kind', 'name', 'created_at', 'mode', 'n_candidates', 'unsupported', 'synthetic')}
            for r in reps])
    if reps:
        pick = st.selectbox('Rapor', [f"{r['kind']} / {r['name']}" for r in reps])
        rep = reps[[f"{r['kind']} / {r['name']}" for r in reps].index(pick)]
        _synthetic_banner(rep)
        if rep.get('choice'):
            st.json(rep['choice'])
        cand = rep['path'] / 'candidates.csv'
        if cand.is_file():
            _csv_table(cand, limit=50)
        md = dd.read_text(rep['path'] / 'decision_report.md')
        if md:
            with st.expander('decision_report.md'):
                st.markdown(md)

# ------------------------------------------------------------------ 6 galeri
with tabs[5]:
    jobs = _jobs()
    _table([{k: j[k] for k in ('job_id', 'status', 'topic', 'decision_type', 'learned_fallback', 'planned_seconds',
                               'duration_seconds', 'privacy', 'video_id', 'failure_step', 'failure_category')}
            for j in jobs])
    with_mp4 = [j for j in jobs if j['mp4']]
    if with_mp4:
        pick = st.selectbox('Video', [f"{j['job_id']} | {j['topic']} | {j['status']}" for j in with_mp4])
        j = with_mp4[[f"{j['job_id']} | {j['topic']} | {j['status']}" for j in with_mp4].index(pick)]
        st.markdown(f"**{j['title']}** - karar: {j['decision_type']} - sure {j['duration_seconds']} sn - "
                    f"gizlilik: {j['privacy']}")
        st.video(j['mp4'].read_bytes())
    else:
        st.info('Yerel MP4 bulunamadi.')

# ------------------------------------------------------------------ 7 performans
with tabs[6]:
    fb = dd.feedback()
    s = fb['summary']
    if not s:
        st.info('Geri bildirim defteri yok. Olusturmak icin: python src/34_feedback_ledger.py')
    else:
        st.caption(f"Defter tarihi: {s.get('created_at_utc')} (yenilemek icin: python src/34_feedback_ledger.py)")
        k = st.columns(4)
        k[0].metric('Defterdeki video', s.get('videos'))
        k[1].metric('Ogrenen model karari', s.get('learned_decisions', '-'))
        k[2].metric('Etiket uygun', s.get('label_eligible'))
        k[3].metric('Tahmin-gercek karsilastirma', s.get('prediction_comparisons', 0))
        if not s.get('prediction_comparisons'):
            st.info(s.get('prediction_note') or 'Gercek performans verisi yok; karsilastirma uretilmedi.')
        st.json({k2: s.get(k2) for k2 in ('by_decision_type', 'by_privacy', 'duration_plan', 'prediction_metrics',
                                         'retraining') if k2 in s})
        _table([{k2: r.get(k2) for k2 in ('video_id', 'topic', 'decision_type', 'planned_duration_seconds',
                                          'duration_seconds', 'privacy', 'label_eligible', 'success', 'label_note')}
                for r in fb['rows']])
        st.caption('Gizli videolarin izlenmesi basari/basarisizlik etiketi olarak KULLANILMAZ.')

# ------------------------------------------------------------------ 8 otomasyon
with tabs[7]:
    a = dd.automation_status()
    if a['stop_file']:
        st.error('STOP dosyasi var: otonom uretim durdurulmus.')
    st.subheader('Son calisma')
    st.code(a['last_run'] or '-')
    c = st.columns(2)
    c[0].markdown('**Zamanlayici kontrolu (son satirlar)**')
    c[0].code(a['scheduler_check'] or '-')
    c[1].markdown('**Dikkat bildirimleri (son satirlar)**')
    c[1].code(a['attention'] or '-')
    runs = dd.run_reports()
    _table([{k: r[k] for k in ('file', 'started_at', 'result', 'stop_code', 'scheduled', 'jobs')} for r in runs])
    with_hw = [r for r in runs if r['hw_csv']]
    if with_hw:
        pick = st.selectbox('Donanim zaman cizelgesi', [r['file'] for r in with_hw])
        tl = dd.hw_timeline(next(r['hw_csv'] for r in with_hw if r['file'] == pick))
        if tl:
            st.line_chart({k: [row[k] for row in tl] for k in ('gpu_temp_c',)})
            st.line_chart({k: [row[k] for row in tl] for k in ('ram_available_mb',)})
    with st.expander('autonomy_state / thermal_state'):
        st.json({'autonomy_state': a['autonomy_state'], 'thermal_state': a['thermal_state']})
