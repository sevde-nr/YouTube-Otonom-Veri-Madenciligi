"""Literature-driven TimePop features, baseline and feature group ablation.
Run: python run_pipeline.py literature_test
All preprocessing is learned on training folds only.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT=Path(__file__).resolve().parents[1]
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi
CSV=ROOT/'data/processed/youtube_dataset_model_ready_growth.csv'
OUT=ROOT/'outputs/literature_ablation'
Y='log_view_delta_per_day'
BASE=['topic','category_id','duration_seconds','publish_hour','publish_day_number','is_weekend',
      'title_length_chars','title_word_count','has_description','has_tags']
CHAN=['channel_subscriber_count','channel_video_count','channel_total_view_count','log_channel_subscribers']
VIDEO=['video_age_days','view_count','like_count','comment_count',
       'log_view_count','views_per_day','engagement_rate']
TIME=['hour_sin','hour_cos','weekday_sin','weekday_cos','month_sin','month_cos']
# All A features should be available at publication; B/C are snapshot-time only.
EXPERIMENTS={
 'A_original':BASE,
 'A_timepop':BASE+TIME,
 'A_no_time':[x for x in BASE if x not in ('publish_hour','publish_day_number','is_weekend')],
 'B_original':BASE+CHAN,
 'B_timepop':BASE+CHAN+TIME,
 'C_original':BASE+CHAN+VIDEO,
 'C_timepop':BASE+CHAN+VIDEO+TIME,
 'C_without_video':BASE+CHAN+TIME,
 'C_without_channel':BASE+VIDEO+TIME,
 'C_without_time':[x for x in BASE if x not in ('publish_hour','publish_day_number','is_weekend')]+CHAN+VIDEO,
 'C_without_title':[x for x in BASE if x not in ('title_length_chars','title_word_count')]+CHAN+VIDEO+TIME,
}
LEAKAGE=['current_view_count','view_delta','view_delta_per_day',Y,'days_between_measurements',
         'video_id','channel_id','collected_at']

def enrich(d):
    hour=pd.to_numeric(d.publish_hour,errors='coerce')
    weekday=pd.to_numeric(d.publish_day_number,errors='coerce')
    month=pd.to_datetime(d.published_at,utc=True,errors='coerce').dt.month
    # Use direct published_at to avoid relying on unknown weekday encoding in source.
    weekday=pd.to_datetime(d.published_at,utc=True,errors='coerce').dt.dayofweek
    for name,v,period in [('hour',hour,24),('weekday',weekday,7),('month',month-1,12)]:
        d[name+'_sin']=np.sin(2*np.pi*v/period)
        d[name+'_cos']=np.cos(2*np.pi*v/period)
    return d

def pipeline(features,model):
    cat=[x for x in features if x=='topic']
    num=[x for x in features if x!='topic']
    tr=[('numeric',Pipeline([('fill',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num)]
    if cat:
        tr.append(('categoric',Pipeline([('fill',SimpleImputer(strategy='most_frequent')),
                                        ('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat))
    return Pipeline([('preprocess',ColumnTransformer(tr,remainder='drop',sparse_threshold=0)),('model',model)])

def metrics(y,p):
    y=np.asarray(y,dtype=float); p=np.asarray(p,dtype=float)
    return {'MAE_log':float(mean_absolute_error(y,p)),
            'RMSE_log':float(np.sqrt(mean_squared_error(y,p))),
            'R2_log':float(r2_score(y,p)),
            'Spearman':float(pd.Series(y).rank().corr(pd.Series(p).rank())) if np.std(p)>1e-12 else None,
            'MAE_views_per_day':float(mean_absolute_error(np.expm1(y),np.expm1(np.clip(p,-20,25))))}

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    require_usable(CSV, 'derived')
    df=enrich(pd.read_csv(CSV,low_memory=False))
    needed=set(sum(EXPERIMENTS.values(),[]))|{Y,'channel_id','published_at','view_delta_per_day','view_count','video_age_days'}
    missing=sorted(needed-set(df.columns))
    if missing:raise ValueError('Missing columns '+str(missing))
    assert not set(LEAKAGE).intersection(set(sum(EXPERIMENTS.values(),[])))
    df[Y]=pd.to_numeric(df[Y],errors='coerce')
    df['date']=pd.to_datetime(df.published_at,utc=True,errors='coerce')
    d=df[df[Y].notna()&df.date.notna()&df.channel_id.notna()].copy().reset_index(drop=True)
    assert (pd.to_numeric(d.view_delta_per_day)>=0).all()
    sp=GroupShuffleSplit(n_splits=1,test_size=.20,random_state=42)
    tr,te=next(sp.split(d,groups=d.channel_id))
    order=np.argsort(d.date.astype('int64').to_numpy(),kind='stable'); n=int(np.ceil(.2*len(d)))
    splits={'channel_holdout':(tr,te),'temporal_holdout':(order[:-n],order[-n:])}
    assert not set(d.iloc[tr].channel_id)&set(d.iloc[te].channel_id)
    # Four model types, but limit ablation runs to HGB for speed; RF on key experiments.
    rows=[]; pred_rows=[]
    for split,(itr,ite) in splits.items():
        ytr=d.iloc[itr][Y].to_numpy(float); yte=d.iloc[ite][Y].to_numpy(float)
        for ex,features in EXPERIMENTS.items():
            families=['HGB']
            if ex in ('A_original','A_timepop','C_original','C_timepop'):
                families+=['RF']
            if ex=='C_original': families+=['Dummy','RateOnly']
            for family in families:
                if family=='RateOnly':
                    # A deliberately simple, train-fitted log-linear baseline from first observation lifetime rate.
                    base=np.maximum(0,pd.to_numeric(d.iloc[itr]['views_per_day'],errors='coerce').to_numpy(float))
                    test=np.maximum(0,pd.to_numeric(d.iloc[ite]['views_per_day'],errors='coerce').to_numpy(float))
                    from sklearn.linear_model import Ridge
                    xtr=np.log1p(base).reshape(-1,1); xte=np.log1p(test).reshape(-1,1)
                    fill=float(np.nanmedian(xtr));xtr=np.nan_to_num(xtr,nan=fill,posinf=fill,neginf=fill);xte=np.nan_to_num(xte,nan=fill,posinf=fill,neginf=fill)
                    model=Ridge(alpha=10).fit(xtr,ytr); prediction=model.predict(xte)
                else:
                    factory={'HGB':lambda:HistGradientBoostingRegressor(max_iter=140,max_leaf_nodes=20,l2_regularization=5.,random_state=42),
                             'RF':lambda:RandomForestRegressor(n_estimators=120,max_depth=12,min_samples_leaf=3,n_jobs=-1,random_state=42),
                             'Dummy':lambda:DummyRegressor(strategy='median')}
                    m=pipeline(features,factory[family]());m.fit(d.iloc[itr][features],ytr)
                    prediction=m.predict(d.iloc[ite][features])
                result={'split':split,'experiment':ex,'model':family,'train_n':len(itr),'test_n':len(ite),**metrics(yte,prediction)}
                rows.append(result)
                print(f'{split:17} {ex:22} {family:8} R2={result["R2_log"]:8.4f} MAE={result["MAE_log"]:.4f}',flush=True)
                if ex in ('C_original','C_timepop') and family in ('HGB','RF','RateOnly'):
                    pred_rows.extend({'split':split,'experiment':ex,'model':family,'video_id':d.iloc[idx]['video_id'],
                                      'actual_log':float(t),'predicted_log':float(p),'actual_views_day':float(np.expm1(t)),
                                      'predicted_views_day':float(np.expm1(np.clip(p,-20,25)))}
                                     for idx,t,p in zip(ite,yte,prediction))
    results=pd.DataFrame(rows)
    results.to_csv(OUT/'literature_ablation_results.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(pred_rows).to_csv(OUT/'holdout_predictions.csv',index=False,encoding='utf-8-sig')
    # Automatically compare A/C time features and main ablations; same split and architecture.
    contrasts=[]
    for split in splits:
        subset=results[(results.split==split)&(results.model=='HGB')].set_index('experiment')
        for new,ref in [('A_timepop','A_original'),('C_timepop','C_original'),
                        ('C_timepop','C_without_video'),('C_timepop','C_without_channel'),
                        ('C_timepop','C_without_time'),('C_timepop','C_without_title')]:
            contrasts.append({'split':split,'comparison':new+' vs '+ref,
                              'delta_R2':round(float(subset.loc[new,'R2_log']-subset.loc[ref,'R2_log']),5),
                              'MAE_improvement_log':round(float(subset.loc[ref,'MAE_log']-subset.loc[new,'MAE_log']),5)})
    pd.DataFrame(contrasts).to_csv(OUT/'ablation_differences.csv',index=False,encoding='utf-8-sig')
    audit={'rows_total':len(df),'rows_used':len(d),'target':Y,
           'forbidden_feature_columns':LEAKAGE,'excluded_leakage_intersection':[],
           'channel_snapshot_warning':'Channel subscriber/video/total view counts are first-collection snapshots; do not treat as historical pre-upload values.',
           'retrospective_warning':'Temporal split sorts by VIDEO PUBLICATION date while outcomes share a later snapshot window. This is retrospective; not a prospective deployment test.',
           'snapshot_window_warning':'Intervals differ across videos. Growth/day is normalized, but not a standardized 7-day horizon.',
           'negative_growth_policy':'Six negative changes retained in CSV but omitted from log-target modeling.',
           'split_details':{name:{'n_train':len(x),'n_test':len(z),
                                  'max_train_published_at':str(d.iloc[x].date.max()),
                                  'min_test_published_at':str(d.iloc[z].date.min())} for name,(x,z) in splits.items()}}
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nResults:',OUT)
    print(pd.DataFrame(contrasts).to_string(index=False))
if __name__=='__main__':main()
