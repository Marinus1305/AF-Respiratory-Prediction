"""AF-specific XGBoost specialization. Original split; validation-only selection.
Test results are exploratory; no new preprocessing is required.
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
    if args.trees<1: raise ValueError('trees must be positive')
    ready=PROC/'model_ready'/mode; meta=json.loads((ready/'execution_metadata.json').read_text()); assert meta['mode']==mode and meta['synthetic_data']==(mode=='demo')
    cfg=json.loads((ROOT/'feature_config.json').read_text()); d=pd.read_csv(ready/'synthetic_test_dataset.csv' if mode=='demo' else PROC/'final_dataset.csv'); splits=pd.read_csv(ready/'split_assignments.csv'); assert d.subject_id.is_unique and splits.subject_id.is_unique
    d=d.merge(splits[['subject_id','split']],on='subject_id',validate='one_to_one'); assert len(d)==len(splits)
    frames=[d[d.split==s].reset_index(drop=True) for s in ['train','validation','test']]
    y,a=[f[cfg['target']].to_numpy(int) for f in frames],[f.af_status.to_numpy(int) for f in frames]; assert all(set(np.unique(2*aa+yy))=={0,1,2,3} for yy,aa in zip(y,a))
    cols=cfg['rhythm_aware_features']; assert not set(cols)&set(cfg['forbidden_features']); p=prep(frames[0],cols,cfg['categorical_features']); X,V,T=[p.transform(f[cols]) for f in frames]
    base=model(args.trees,42); base.fit(X,y[0]); af=a[0]==1
    candidates={'shared':base}
    for n in [10,25,50]:
        m=model(n,42); m.set_params(max_depth=2,learning_rate=.02,reg_lambda=5,min_child_weight=5); m.fit(X[af],y[0][af],xgb_model=base.get_booster()); candidates[f'transfer_{n}']=m
    m=model(100,42); m.set_params(max_depth=2,reg_lambda=5); m.fit(X[af],y[0][af]); candidates['af_only']=m
    # Non-AF patients always use the same shared model. AF-only models are routed only to AF.
    def score(m,x,g):
        q=base.predict_proba(x)[:,1]; q[g==1]=m.predict_proba(x[g==1])[:,1]; return q
    def threshold_pair(vp,target):
        return [float(np.sort(vp[(a[1]==k)&(y[1]==1)])[::-1][int(np.ceil((target if k==1 else .8)*sum((a[1]==k)&(y[1]==1))))-1]) for k in [0,1]]
    def rows_for(vp,pp,yy,aa,target):
        ts=threshold_pair(vp,target)
        for policy in ['global','group_specific']:
            thresholds=[cutoff(vp,y[1],a[1],target)]*2 if policy=='global' else ts
            for group,mask in [('AF',aa==1),('Non-AF',aa==0),('Overall',np.ones(len(aa),bool))]:
                z=yy[mask]; q=pp[mask]; pred=q>=np.asarray(thresholds)[aa[mask]]; tp=int(sum(pred&(z==1))); fp=int(sum(pred&(z==0))); fn=int(sum(~pred&(z==1))); tn=int(sum(~pred&(z==0)))
                yield dict(policy=policy,target=target,group=group,threshold_af=thresholds[1],threshold_non_af=thresholds[0],auroc=roc_auc_score(z,q),auprc=average_precision_score(z,q),sensitivity=tp/(tp+fn),fpr=fp/(fp+tn),tp=tp,fp=fp,fn=fn,tn=tn,false_alarms_per_true_alarm=fp/tp if tp else np.nan)
    valrows=[]; testrows=[]; vpred={}
    for name,m in candidates.items():
        vp=score(m,V,a[1]); vpred[name]=vp
        for target in [.8,.9]: valrows.extend(dict(model=name,**r) for r in rows_for(vp,vp,y[1],a[1],target))
    val=pd.DataFrame(valrows); selected=val.query("group=='AF' and policy=='group_specific' and target==0.9").sort_values(['fpr','auroc'],ascending=[True,False]).iloc[0].model
    print(val.query("group=='AF' and policy=='group_specific' and target==0.9") [['model','sensitivity','fpr','auroc']].to_string(index=False)); print('Selected on validation:',selected)
    for name in dict.fromkeys(['shared',selected]):
        pp=score(candidates[name],T,a[2]); vp=vpred[name]
        for target in [.8,.9]: testrows.extend(dict(model=name,**r) for r in rows_for(vp,pp,y[2],a[2],target))
    out=ROOT/'results/v2'/mode/'af_xgboost_transfer'; out.mkdir(parents=True,exist_ok=True)
    import joblib
    base.save_model(str(out/'shared_model.json')); candidates[selected].save_model(str(out/'selected_af_model.json')); joblib.dump(p,out/'preprocessor.joblib')
    val.to_csv(out/'validation_metrics.csv',index=False); test=pd.DataFrame(testrows); test.to_csv(out/'exploratory_test_metrics.csv',index=False)
    (out/'configuration.json').write_text(json.dumps({'mode':mode,'selected':selected,'base_trees':args.trees,'features':cols,'test_status':'previously inspected; exploratory','routing':'shared for non-AF; selected expert for AF','selected_thresholds':{str(t):threshold_pair(vpred[selected],t) for t in [.8,.9]}},indent=2))
    print(test[test.group=='AF'].to_string(index=False)); print('Saved:',out)
if __name__=='__main__': main()
