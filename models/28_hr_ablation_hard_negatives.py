"""HR ablation and OOF hard-negative mining. Original split; development-only selection.
Requires Step 11 outputs and original feature_config.json. Test is exploratory.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score
from xgboost import XGBClassifier
ROOT=Path(__file__).resolve().parents[1]; PROC=ROOT/'data'/'processed'

def prep(d,cols,cats):
    num=[c for c in cols if c not in cats]; cat=[c for c in cols if c in cats]
    return ColumnTransformer([('num',SimpleImputer(strategy='median',keep_empty_features=True),num),('cat',make_pipeline(SimpleImputer(strategy='constant',fill_value='Unknown'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cat)],remainder='drop').fit(d[cols])

def model(n,seed):
    return XGBClassifier(n_estimators=n,max_depth=4,learning_rate=.03,subsample=.8,colsample_bytree=.8,min_child_weight=5,reg_alpha=.1,reg_lambda=1,objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=seed,n_jobs=4)

def cutoff(p,y,a,target):
    # Single global threshold meeting both development constraints.
    def q(m,s): return np.sort(p[m])[::-1][int(np.ceil(s*m.sum()))-1]
    return float(min(q(y==1,.8),q((y==1)&(a==1),target)))

def metrics(p,y,a,t):
    for group,m in [('AF',a==1),('Non-AF',a==0),('Overall',np.ones(len(a),bool))]:
        yy=y[m]; pp=p[m]; pred=pp>=t; tp=int(sum(pred&(yy==1))); fp=int(sum(pred&(yy==0))); fn=int(sum(~pred&(yy==1))); tn=int(sum(~pred&(yy==0)))
        yield dict(group=group,threshold=t,auroc=roc_auc_score(yy,pp),auprc=average_precision_score(yy,pp),sensitivity=tp/(tp+fn),fpr=fp/(fp+tn),tp=tp,fp=fp,fn=fn,tn=tn,false_alarms_per_true_alarm=fp/tp if tp else np.nan)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['demo','full'],required=True); ap.add_argument('--trees',type=int,default=200); args=ap.parse_args(); mode=args.mode
    ready=PROC/'model_ready'/mode; meta=json.loads((ready/'execution_metadata.json').read_text()); assert meta['mode']==mode and meta['synthetic_data']==(mode=='demo')
    cfg=json.loads((ROOT/'feature_config.json').read_text()); d=pd.read_csv(ready/'synthetic_test_dataset.csv' if mode=='demo' else PROC/'final_dataset.csv'); splits=pd.read_csv(ready/'split_assignments.csv'); assert d.subject_id.is_unique and splits.subject_id.is_unique
    d=d.merge(splits[['subject_id','split']],on='subject_id',validate='one_to_one'); assert len(d)==len(splits)
    frames=[d[d.split==s].reset_index(drop=True) for s in ['train','validation','test']]; tr,va,te=frames
    y,a=[f[cfg['target']].to_numpy(int) for f in frames],[f.af_status.to_numpy(int) for f in frames]; assert all(set(np.unique(2*aa+yy))=={0,1,2,3} for yy,aa in zip(y,a))
    cols=cfg['rhythm_aware_features']; cats=cfg['categorical_features']; hr=set(cfg['gated_hr_features']); conventional=set(cfg['standard_features'])&hr
    variants={'all_hr':cols,'no_hr':[c for c in cols if c not in hr],'robust_hr_only':[c for c in cols if c not in conventional]}
    assert not set(cols)&set(cfg['forbidden_features'])
    # OOF predictions only on training patients, with fold-local imputation/encoding.
    oof=np.full(len(tr),np.nan)
    for i,(fit,hold) in enumerate(StratifiedKFold(3,shuffle=True,random_state=42).split(tr,2*a[0]+y[0])):
        p=prep(tr.iloc[fit],cols,cats); m=model(args.trees,42+i); m.fit(p.transform(tr.iloc[fit][cols]),y[0][fit]); oof[hold]=m.predict_proba(p.transform(tr.iloc[hold][cols]))[:,1]
    assert np.isfinite(oof).all()
    neg=(a[0]==1)&(y[0]==0); hard=neg&(oof>=np.quantile(oof[neg],.75)); print('OOF hard AF negatives:',int(hard.sum()),flush=True)
    candidates={}; valrows=[]; testrows=[]; configs={}
    for name,features in list(variants.items())+[(f'hard_negative_x{w}',cols) for w in [2,4]]:
        p=prep(tr,features,cats); X,V,T=[p.transform(f[features]) for f in frames]; weights=np.ones(len(tr));
        if name.startswith('hard_negative'): weights[hard]=int(name[-1]); weights/=weights.mean()
        m=model(args.trees,42); m.fit(X,y[0],sample_weight=weights); vp=m.predict_proba(V)[:,1]
        candidates[name]=(m,p,features,T,vp); configs[name]={'features':features,'trees':args.trees}
        for target in [.8,.9]:
            t=cutoff(vp,y[1],a[1],target); rows=list(metrics(vp,y[1],a[1],t)); valrows.extend(dict(model=name,target=target,**r) for r in rows)
        print(name,'validation AF FPR at 90% target:',rows[0]['fpr'],flush=True)
    val=pd.DataFrame(valrows); selected=val[(val.group=='AF')&(val.target==.9)].sort_values(['fpr','auroc'],ascending=[True,False]).iloc[0].model
    # Report predefined ablations and the development-selected candidate; never select using test.
    out=ROOT/'results/v2'/mode/'hr_ablation_hard_negatives'; out.mkdir(parents=True,exist_ok=True)
    import joblib
    for name in dict.fromkeys(['all_hr','no_hr','robust_hr_only',selected]):
        m,p,features,T,vp=candidates[name]; tp=m.predict_proba(T)[:,1]
        for target in [.8,.9]:
            t=cutoff(vp,y[1],a[1],target); testrows.extend(dict(model=name,target=target,selected_on_validation=name==selected,**r) for r in metrics(tp,y[2],a[2],t))
        if name==selected: m.save_model(str(out/'selected_xgboost.json')); joblib.dump(p,out/'selected_preprocessor.joblib')
    val.to_csv(out/'validation_metrics.csv',index=False); test=pd.DataFrame(testrows); test.to_csv(out/'exploratory_test_metrics.csv',index=False)
    (out/'configuration.json').write_text(json.dumps({'mode':mode,'selected':selected,'models':configs,'hard_negative_fraction':.25,'test_status':'previously inspected; exploratory'},indent=2)); print('Selected on validation:',selected); print(test[test.group=='AF'].to_string(index=False)); print('Saved:',out)
if __name__=='__main__': main()
