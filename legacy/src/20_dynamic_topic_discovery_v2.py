from pathlib import Path
import argparse, json, re
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_samples
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/youtube_dataset_model_ready.csv'
OUT = ROOT / 'outputs/topic_discovery_v2'
STOP = sorted(set(ENGLISH_STOP_WORDS) | set('short shorts viral trending video videos facts fact amazing interesting mind blowing explained explain did know subscribe channel follow instagram youtube tiktok watch like share comment hashtags educational education best top new world copyright disclaimer fair use rights reserved permission section purposes reporting member membership link links official credit credits don didn'.split()))
BOILER = re.compile(r'copyright disclaimer|fair use|all rights reserved|follow me|become a member|subscribe to|for business inquiries|copyright act', re.I)

def clean(value, description=False):
    text = str(value) if pd.notna(value) else ''
    if description:
        text = BOILER.split(text)[0]
    text = re.sub(r'https?://\S+|www\.\S+|@\w+', ' ', text.lower())
    text = re.sub(r'#\w+', ' ', text)
    return ' '.join(re.findall(r'[a-z][a-z0-9-]+', text))

def run(data, out):
    df = pd.read_csv(data)
    audit = {'input':len(df)}
    df = df.loc[df.detected_language.eq('en') & df.content_status.eq('KEEP')].drop_duplicates('video_id').copy()
    audit['eligible']=len(df)
    for col in ['views_per_day','relative_view_performance','engagement_rate','video_age_days']:
        df[col]=pd.to_numeric(df[col],errors='coerce').replace([np.inf,-np.inf],np.nan)
    df=df.loc[df.views_per_day.ge(0)&df.video_age_days.ge(0)].copy()
    audit['valid_metrics']=len(df)
    df['clean_title']=df.title.map(clean)
    df['clean_tags']=df.tags.map(clean)
    df['clean_description']=df.description.map(lambda x: clean(x,True)).str.split().str[:60].str.join(' ')
    df=df.loc[df.clean_title.str.len().gt(0)].copy()
    audit['nonempty_title']=len(df)
    # Retain the newest observation of each near-identical title, not the most viewed.
    df=df.sort_values(['video_age_days','video_id']).reset_index(drop=True)
    t=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)).fit_transform(df.clean_title)
    sim=cosine_similarity(t,dense_output=False).tocsr()
    keep=np.ones(len(df),dtype=bool)
    for i in range(len(df)):
        if not keep[i]: continue
        row=sim.getrow(i)
        keep[row.indices[(row.data>=.90)&(row.indices>i)]]=False
    df=df.loc[keep].copy()
    audit['after_title_dedup']=len(df)
    for col in ['views_per_day','relative_view_performance','engagement_rate']:
        df[col+'_rank']=df[col].where(df[col].ge(0)).rank(pct=True).fillna(.5)
    df['recency_rank']=(-df.video_age_days).rank(pct=True)
    candidates=[]; skipped=[]; excluded_small=0; excluded_zero=0
    for topic,g in df.groupby('topic'):
        g=g.reset_index(drop=True)
        if len(g)<15:
            skipped.append({'category':str(topic),'count':len(g),'reason':'small_category'}); continue
        blocks=[]; names=[]
        for col,weight in [('clean_title',.70),('clean_tags',.15),('clean_description',.15)]:
            v=TfidfVectorizer(stop_words=STOP,ngram_range=(1,2),min_df=2,max_df=.75,max_features=10000,sublinear_tf=True)
            try: b=v.fit_transform(g[col])
            except ValueError: continue
            blocks.append(b*np.sqrt(weight)); names.extend(v.get_feature_names_out())
        if not blocks:
            skipped.append({'category':str(topic),'count':len(g),'reason':'empty_vocabulary'}); continue
        x=normalize(hstack(blocks).tocsr()); valid=np.asarray(x.getnnz(axis=1)>0).ravel()
        excluded_zero+=int((~valid).sum()); x=x[valid]; g=g.loc[valid].reset_index(drop=True)
        if len(g)<15:
            skipped.append({'category':str(topic),'count':len(g),'reason':'small_after_vectorization'}); continue
        k=min(15,max(2,round(np.sqrt(len(g)/5))))
        model=KMeans(n_clusters=k,random_state=42,n_init=10)
        labels=model.fit_predict(x)
        sil=silhouette_samples(x,labels,metric='cosine') if 1<len(set(labels))<len(g) else np.zeros(len(g))
        for label in sorted(set(labels)):
            idx=np.flatnonzero(labels==label); support=len(idx)
            if support<10: excluded_small+=support; continue
            group=g.iloc[idx]; center=model.cluster_centers_[label]
            weights={}
            for term,w in zip(names,center): weights[term]=weights.get(term,0)+float(w)
            top=sorted(weights,key=weights.get,reverse=True)[:10]
            coherence=float(cosine_similarity(x[idx],center.reshape(1,-1)).mean())
            silhouette=float(sil[idx].mean())
            diversity=float(group.channel_id.nunique()/support)
            def robust(col): return (support*float(group[col].median())+30*.5)/(support+30)
            performance=.35*robust('views_per_day_rank')+.25*robust('relative_view_performance_rank')+.15*robust('engagement_rate_rank')+.15*robust('recency_rank')+.10*min(support/50,1)
            quality=.45*coherence+.30*max(0,silhouette)+.25*diversity
            score=.75*performance+.25*quality
            examples=group.iloc[np.argsort(model.transform(x[idx])[:,label])].drop_duplicates('channel_id').head(5)
            candidates.append(dict(category=str(topic),cluster_id=int(label),keywords=top,support=support,score=round(score,6),performance_score=round(performance,6),quality_score=round(quality,6),silhouette=round(silhouette,6),coherence=round(coherence,6),channel_diversity=round(diversity,6),median_views_per_day=float(group.views_per_day.median()),example_titles=examples.title.tolist(),example_video_ids=examples.video_id.astype(str).tolist()))
    candidates.sort(key=lambda c:(-c['score'],-c['support'],c['category'],c['cluster_id']))
    if not candidates: raise RuntimeError('Yeterli destekli konu kumesi bulunamadi.')
    audit.update(excluded_small_clusters=excluded_small,excluded_zero_vectors=excluded_zero,skipped_categories=skipped,reported_support=sum(c['support'] for c in candidates))
    report=dict(method='Weighted field TF-IDF + KMeans + heuristic quality/performance ranking',eligible_videos=len(df),candidate_count=len(candidates),selected_candidate=candidates[0],candidates=candidates,audit=audit,limitations=['Heuristic weights and duplicate threshold are not validated.','Title similarity may remove distinct videos.','Language labels are inherited; mixed-language content can remain.','No live trend or production history check.','Keywords are not verified facts.'])
    out.mkdir(parents=True,exist_ok=True)
    (out/'topic_discovery_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(candidates).to_csv(out/'topic_candidates.csv',index=False,encoding='utf-8-sig')
    print(json.dumps(audit,indent=2,ensure_ascii=False))
    for c in candidates[:10]: print(c['category'],'|',', '.join(c['keywords'][:5]),'| N=',c['support'],'| Puan=',c['score'],'| Silhouette=',c['silhouette'])
    print('Rapor:',out/'topic_discovery_report.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=DATA); p.add_argument('--output-dir',type=Path,default=OUT); a=p.parse_args(); run(a.data,a.output_dir)
