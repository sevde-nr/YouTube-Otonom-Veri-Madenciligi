from pathlib import Path
import argparse
import json
import re
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/youtube_dataset_model_ready.csv'
OUT = ROOT / 'outputs/topic_discovery'
STOP = sorted(set(ENGLISH_STOP_WORDS) | set('short shorts viral trending video videos facts fact amazing interesting mind blowing explained explain did know subscribe channel follow instagram youtube tiktok watch like share comment hashtags educational education best top new world'.split()))

def clean(value):
    text = str(value) if pd.notna(value) else ''
    text = re.sub(r'https?://\S+|www\.\S+|@\w+', ' ', text.lower())
    text = re.sub(r'#[\w]+', ' ', text)
    return ' '.join(re.findall(r'[a-z][a-z0-9-]+', text))

def run(data, out):
    df = pd.read_csv(data)
    df = df.loc[df.detected_language.eq('en') & df.content_status.eq('KEEP')].copy()
    df = df.drop_duplicates('video_id')
    for col in ['views_per_day','relative_view_performance','engagement_rate','video_age_days']:
        df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf,-np.inf],np.nan)
    df = df.loc[df.views_per_day.ge(0) & df.video_age_days.ge(0)].copy()
    # Global percentile ranks allow cross-category comparisons and limit outlier influence.
    for col in ['views_per_day','relative_view_performance','engagement_rate']:
        df[col+'_rank'] = df[col].where(df[col].ge(0)).rank(pct=True).fillna(.5)
    df['recency_rank'] = (-df.video_age_days).rank(pct=True)
    df['clean_title'] = df.title.map(clean)
    df['clean_tags'] = df.tags.map(clean)
    df['clean_description'] = df.description.map(clean).str.split().str[:80].str.join(' ')
    df['text'] = (df.clean_title+' '+df.clean_title+' '+df.clean_tags+' '+df.clean_description)
    candidates=[]
    for topic,g in df.groupby('topic'):
        g=g.loc[g.clean_title.str.len().gt(0)].copy().reset_index(drop=True)
        if len(g)<15: continue
        vectorizer=TfidfVectorizer(stop_words=STOP,ngram_range=(1,3),min_df=3,max_df=.65,max_features=12000,sublinear_tf=True)
        try: x=vectorizer.fit_transform(g.text)
        except ValueError: continue
        k=min(15,max(2,round(np.sqrt(len(g)/5))))
        model=KMeans(n_clusters=k,random_state=42,n_init=10)
        labels=model.fit_predict(x)
        terms=vectorizer.get_feature_names_out()
        for label in sorted(set(labels)):
            idx=np.flatnonzero(labels==label)
            if len(idx)<10: continue
            group=g.iloc[idx]
            center=model.cluster_centers_[label]
            top=terms[np.argsort(center)[::-1][:10]].tolist()
            support=len(group)
            # Shrink cluster percentile scores toward the neutral midpoint.
            def robust(col): return (support*float(group[col].median())+30*.5)/(support+30)
            score=(.35*robust('views_per_day_rank')+.25*robust('relative_view_performance_rank')+.15*robust('engagement_rate_rank')+.15*robust('recency_rank')+.10*min(support/50,1))
            distances=model.transform(x[idx])[:,label]
            examples=group.iloc[np.argsort(distances)[:5]]
            candidates.append({'category':str(topic),'cluster_id':int(label),'keywords':top,'support':support,'score':round(score,6),'median_views_per_day':float(group.views_per_day.median()),'example_titles':examples.title.tolist(),'example_video_ids':examples.video_id.astype(str).tolist()})
    candidates.sort(key=lambda c:(-c['score'],-c['support'],c['category'],c['cluster_id']))
    if not candidates: raise RuntimeError('Yeterli destekli konu kumesi bulunamadi.')
    out.mkdir(parents=True,exist_ok=True)
    report={'method':'TF-IDF + KMeans + descriptive percentile ranking','eligible_videos':len(df),'candidate_count':len(candidates),'selected_candidate':candidates[0],'candidates':candidates,'limitations':['Heuristic scores, not validated future forecasts.','Cluster keywords are candidate topics, not verified facts.','Recency is relative to dataset collection, not live date.','Novelty against production history is not implemented yet.']}
    (out/'topic_discovery_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(candidates).to_csv(out/'topic_candidates.csv',index=False,encoding='utf-8-sig')
    print('Uygun video:',len(df),'| Aday:',len(candidates))
    for c in candidates[:10]: print(c['category'],'|',', '.join(c['keywords'][:5]),'| N=',c['support'],'| Puan=',c['score'])
    print('Rapor:',out/'topic_discovery_report.json')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--output-dir',type=Path,default=OUT)
    a=p.parse_args(); run(a.data,a.output_dir)
