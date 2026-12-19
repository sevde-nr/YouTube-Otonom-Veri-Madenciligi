"""Discover specific phrases from V2 clusters; optionally validate via YouTube metadata."""
import argparse, json, re, math, importlib.util
from pathlib import Path
from datetime import datetime, timezone, timedelta
from statistics import median
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/topic_selection'
STOP=set(ENGLISH_STOP_WORDS)|set('shorts short viral facts fact amazing insane sigma moments ranking random things video videos ai tech science space physics hindi funny fyp explained explain official best top new really gk quiz question questions answer answers knowledge'.split())
def tokens(s):
    return re.findall(r'[a-z]+',re.sub(r'#\S+|https?://\S+',' ',s.lower()))
def contains(title, phrase):
    return ' '+phrase+' ' in ' '+' '.join(tokens(title))+' '
def main():
    p=argparse.ArgumentParser();p.add_argument('--live',action='store_true');p.add_argument('--max-searches',type=int,default=6);a=p.parse_args()
    if not 2<=a.max_searches<=10: p.error('max-searches must be 2..10')
    report=json.loads((ROOT/'outputs/topic_discovery_v2/topic_discovery_report.json').read_text(encoding='utf-8'))
    history=['gps','global positioning system']
    hp=OUT/'production_history.json'
    if hp.exists(): history+=json.loads(hp.read_text(encoding='utf-8'))
    candidates=[]
    for c in report['candidates']:
        for phrase in c['keywords']:
            w=tokens(phrase)
            if not 2<=len(w)<=3 or len(set(w))!=len(w) or any(t in STOP for t in w): continue
            phrase=' '.join(w)
            if phrase in {'general knowledge','questions answers','knowledge questions','artificial intelligence','machine learning','gk questions'}: continue
            if any(set(w)&set(tokens(h)) for h in history): continue
            hits=sum(contains(t,phrase) for t in c['example_titles'])
            if not hits: continue
            score=.65*c['score']+.35*hits/len(c['example_titles'])
            candidates.append(dict(topic=phrase,category=c['category'],cluster_id=c['cluster_id'],cluster_support=c['support'],example_title_hits=hits,historical_score=round(score,6),example_titles=c['example_titles']))
    candidates.sort(key=lambda c:c['historical_score'],reverse=True)
    unique=[];seen=set()
    for c in candidates:
        if c['topic'] not in seen: unique.append(c);seen.add(c['topic'])
    # Diversify API shortlist by taking the strongest candidate per category first.
    shortlist=[];cats=set()
    for c in unique:
        if c['category'] not in cats: shortlist.append(c);cats.add(c['category'])
    shortlist=(shortlist+[c for c in unique if c not in shortlist])[:a.max_searches]
    if a.live:
        spec=importlib.util.spec_from_file_location('research',ROOT/'src/16_live_youtube_research.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        yt=m.service();now=datetime.now(timezone.utc);after=(now-timedelta(days=45)).isoformat().replace('+00:00','Z')
        for c in shortlist:
            result=yt.search().list(part='id',type='video',q=c['topic'],publishedAfter=after,maxResults=25,relevanceLanguage='en',safeSearch='moderate').execute()
            ids=list(dict.fromkeys(x['id']['videoId'] for x in result.get('items',[]) if x.get('id',{}).get('videoId')))
            rows=[]
            if ids:
                result=yt.videos().list(part='snippet,statistics,contentDetails',id=','.join(ids)).execute()
                for x in result.get('items',[]):
                    s=x['snippet'];d=m.iso_seconds(x['contentDetails']['duration'])
                    if not d or not 5<=d<=60 or not contains(s['title'],c['topic']): continue
                    lang=s.get('defaultAudioLanguage') or s.get('defaultLanguage') or ''
                    if lang and not lang.lower().startswith('en'): continue
                    age=max(1,(now-m.to_utc(s['publishedAt'])).total_seconds()/86400)
                    rows.append(dict(video_id=x['id'],title=s['title'],channel_id=s['channelId'],views_per_day=int(x['statistics'].get('viewCount',0))/age))
            c['live_records']=rows;c['live_support']=len(rows);c['live_channels']=len({r['channel_id'] for r in rows});c['live_median_views_per_day']=median([r['views_per_day'] for r in rows]) if rows else 0
        eligible=[c for c in shortlist if c['live_support']>=3 and c['live_channels']>=2]
        for c in eligible:
            rank=sum(x['live_median_views_per_day']<=c['live_median_views_per_day'] for x in eligible)/len(eligible)
            c['final_score']=round(.6*c['historical_score']+.4*rank,6)
        eligible.sort(key=lambda c:c['final_score'],reverse=True)
    else: eligible=unique
    selected=[]
    for c in eligible:
        if all(c['category']!=s['category'] and not(set(tokens(c['topic']))&set(tokens(s['topic']))) for s in selected): selected.append(c)
        if len(selected)==2: break
    OUT.mkdir(parents=True,exist_ok=True)
    result=dict(status='success' if len(selected)==2 else 'insufficient_candidates',mode='live' if a.live else 'historical_preview',candidate_count=len(unique),selected=selected,shortlist=shortlist,limitations=['Heuristic phrase filtering and scoring; only five representative titles per cluster.','YouTube metadata is not factual verification or a forecast.','Historical preview is not live validation.','Production history must be updated after successful production.'])
    (OUT/'topic_selection_report.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','mode','candidate_count','selected')},indent=2,ensure_ascii=False))
    print('Report:',OUT/'topic_selection_report.json')
    return 0 if len(selected)==2 else 1
if __name__=='__main__': raise SystemExit(main())
