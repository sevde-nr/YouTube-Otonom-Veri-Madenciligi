"""YouTube growth prediction: leakage-conscious channel and temporal evaluation.
Usage from project root: python src/07_growth_modeling.py
Dependencies: pandas numpy scikit-learn
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi
TARGET = 'log_view_delta_per_day'
# Only fields known before upload, excluding raw title/text to prevent high-cardinality artifacts.
PRE_UPLOAD = ['topic','category_id','duration_seconds','publish_hour','publish_day_number',
              'is_weekend','title_length_chars','title_word_count','has_description','has_tags']
# Channel stats were collected at the first snapshot, NOT historically at upload time.
CHANNEL_SNAPSHOT = ['channel_subscriber_count','channel_video_count',
                    'channel_total_view_count','log_channel_subscribers']
# Video stats below are known at the FIRST measurement, not at video publication.
EARLY_SNAPSHOT = ['video_age_days','view_count','like_count','comment_count',
                  'log_view_count','views_per_day','engagement_rate']
EXPERIMENTS = {'A_pre_upload':PRE_UPLOAD,
               'B_plus_channel_snapshot':PRE_UPLOAD+CHANNEL_SNAPSHOT,
               'C_plus_first_video_snapshot':PRE_UPLOAD+CHANNEL_SNAPSHOT+EARLY_SNAPSHOT}
NUMERIC = set(PRE_UPLOAD+CHANNEL_SNAPSHOT+EARLY_SNAPSHOT)-{'topic'}


def make_pipeline(model, features):
    numeric = [c for c in features if c in NUMERIC]
    categorical = [c for c in features if c not in numeric]
    transformers=[]
    if numeric:
        transformers.append(('num', Pipeline([('impute',SimpleImputer(strategy='median')),
                                             ('scale',StandardScaler())]),numeric))
    if categorical:
        transformers.append(('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                                              ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),categorical))
    return Pipeline([('preprocess',ColumnTransformer(transformers,remainder='drop',sparse_threshold=0)),
                     ('regressor',model)])

def spearman(a,b):
    
    if np.std(a) == 0 or np.std(b) == 0:
        return float('nan')
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))

def evaluate(y, yhat):
    y=np.asarray(y,float); yhat=np.asarray(yhat,float)
    return {'MAE_log':float(mean_absolute_error(y,yhat)),
            'RMSE_log':float(np.sqrt(mean_squared_error(y,yhat))),
            'R2_log':float(r2_score(y,yhat)),
            'Spearman_log':spearman(y,yhat),
            # Target is log1p(daily delta). expm1 returns daily delta, in views/day.
            'MAE_views_per_day':float(mean_absolute_error(np.expm1(y),np.expm1(np.clip(yhat,-20,30))))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=PROJECT_ROOT/'data/processed/youtube_dataset_model_ready_growth.csv')
    ap.add_argument('--output',type=Path,default=PROJECT_ROOT/'outputs/growth_modeling')
    ap.add_argument('--test-size',type=float,default=.20)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    require_usable(args.input, 'derived')
    df=pd.read_csv(args.input,low_memory=False)
    needed=set(sum(EXPERIMENTS.values(),[]))|{TARGET,'channel_id','published_at','view_delta_per_day'}
    absent=sorted(needed-set(df.columns))
    if absent: raise ValueError(f'Missing required columns: {absent}')
    data=df.loc[pd.to_numeric(df[TARGET],errors='coerce').notna()].copy()
    data[TARGET]=pd.to_numeric(data[TARGET],errors='raise')
    data['published_dt']=pd.to_datetime(data['published_at'],utc=True,errors='coerce')
    data=data.loc[data['published_dt'].notna() & data['channel_id'].notna()].reset_index(drop=True)
    assert (pd.to_numeric(data['view_delta_per_day'],errors='coerce')>=0).all()
    # Group-aware split: no channel shared across train and test.
    group_split=GroupShuffleSplit(n_splits=1,test_size=args.test_size,random_state=42)
    gi,gj=next(group_split.split(data,groups=data['channel_id']))
    assert not (set(data.loc[gi,'channel_id']) & set(data.loc[gj,'channel_id']))
    # Publication time-based test; all future publication timestamps are strictly later.
    order=np.argsort(data['published_dt'].astype('int64').to_numpy(),kind='stable')
    n_test=max(1,int(np.ceil(len(data)*args.test_size)))
    ti,tj=order[:-n_test],order[-n_test:]
    assert data.loc[ti,'published_dt'].max()<=data.loc[tj,'published_dt'].min()
    splits={'channel_holdout':(gi,gj),'temporal_holdout':(ti,tj)}
    models={'Dummy':lambda:DummyRegressor(strategy='median'),
            'Ridge':lambda:Ridge(alpha=10.0),
            'RandomForest':lambda:RandomForestRegressor(n_estimators=120,max_depth=12,min_samples_leaf=3,random_state=42,n_jobs=-1),
            'HistGradientBoosting':lambda:HistGradientBoostingRegressor(max_iter=140,max_leaf_nodes=20,l2_regularization=5.0,random_state=42)}
    summary={'input':str(args.input),'rows_total':len(df),'rows_modelled':len(data),
             'target':TARGET,'experiments':EXPERIMENTS,
             'leakage_excluded':['video_id','channel_id as feature','current_view_count','view_delta',
                                  'view_delta_per_day','log_view_delta_per_day','days_between_measurements',
                                  'collected_at as feature'],
             'note':'B/C use CURRENT first-snapshot variables: not valid for pre-upload strategy.',
             'splits':{name:{'n_train':len(tr),'n_test':len(te),
                             'train_max_published_at':str(data.loc[tr,'published_dt'].max()),
                             'test_min_published_at':str(data.loc[te,'published_dt'].min()),
                             'train_channels':int(data.loc[tr,'channel_id'].nunique()),
                             'test_channels':int(data.loc[te,'channel_id'].nunique())}
                       for name,(tr,te) in splits.items()}}
    rows=[]
    for split_name,(tr,te) in splits.items():
        for experiment,features in EXPERIMENTS.items():
            Xtr=data.loc[tr,features]; Xte=data.loc[te,features]
            ytr=data.loc[tr,TARGET].to_numpy(float); yte=data.loc[te,TARGET].to_numpy(float)
            for model_name,factory in models.items():
                pipeline=make_pipeline(factory(),features)
                pipeline.fit(Xtr,ytr)
                pred=pipeline.predict(Xte)
                row={'split':split_name,'experiment':experiment,'model':model_name,
                     'n_train':len(tr),'n_test':len(te),**evaluate(yte,pred)}
                rows.append(row)
                print(f"{split_name:17} {experiment:29} {model_name:20} R2={row['R2_log']:8.4f} MAE={row['MAE_log']:.4f}",flush=True)
    results=pd.DataFrame(rows)
    results.to_csv(args.output/'growth_model_comparison.csv',index=False,encoding='utf-8-sig')
    (args.output/'experiment_metadata.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nSaved:',args.output/'growth_model_comparison.csv')
    print('Top per split by MAE_log:')
    print(results.sort_values('MAE_log').groupby('split').head(3)[['split','experiment','model','MAE_log','R2_log']].to_string(index=False))

if __name__=='__main__':
    main()
