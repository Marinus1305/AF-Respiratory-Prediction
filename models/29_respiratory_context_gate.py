"""Paired repeated CV, fold-local preprocessing and inner validation thresholds.
Default excludes original holdout; --all-patients is exploratory only.
Reliability proxies are charted HR variability, not ECG HRV.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import RepeatedStratifiedKFold,train_test_split
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.preprocessing import StandardScaler,OneHotEncoder
ROOT=Path(__file__).resolve().parents[1]; PROC=ROOT/'data'/'processed'

def reliability(d,mode):
    if mode=='demo':
        # Synthetic fixture only: no clinical data mixed into demo.
        return pd.DataFrame({'hr_missing_fraction':np.nan,'within_hour_hr_sd':np.nan,'hourly_hr_change':np.nan,'hr_pulse_disagreement':np.nan,'hr_pulse_pairs':0},index=d.index)
    import duckdb
    cohort=pd.read_csv(PROC/'cohort_with_af.csv',usecols=['stay_id','intime','prediction_time'],parse_dates=['intime','prediction_time'])
    cohort=cohort[cohort.stay_id.isin(d.stay_id)]
    dic=pd.read_csv(ROOT/'data/raw/icu/d_items.csv.gz')
    # Only explicitly pulse-oximeter-derived pulse-rate labels, never SpO2 saturation.
    labels=dic.label.fillna('').str.lower(); pulse=dic.loc[labels.str.contains(r'(?=.*(?:pulseox|pulse ox|oximetr))(?=.*(?:pulse rate|heart rate|\bpr\b))',regex=True),'itemid'].astype(int).tolist()
    print('Pulse rate candidate IDs:',pulse,flush=True)
    ids=[220045]+pulse; con=duckdb.connect(); con.register('cohort',cohort)
    q=f'''WITH v AS (SELECT DISTINCT c.stay_id, c.itemid, CAST(c.charttime AS TIMESTAMP) ct, TRY_CAST(c.valuenum AS DOUBLE) val, floor(date_diff('second',e.intime,CAST(c.charttime AS TIMESTAMP))/3600.0) h FROM read_csv_auto(?) c JOIN cohort e ON c.stay_id=e.stay_id WHERE c.itemid IN ({','.join(map(str,ids))}) AND CAST(c.charttime AS TIMESTAMP)>=e.intime AND CAST(c.charttime AS TIMESTAMP)<e.prediction_time AND TRY_CAST(c.storetime AS TIMESTAMP)<e.prediction_time AND TRY_CAST(c.valuenum AS DOUBLE) BETWEEN 20 AND 250), hours AS (SELECT stay_id,h,median(val) FILTER(WHERE itemid=220045) hr,stddev_samp(val) FILTER(WHERE itemid=220045) hr_sd, median(val) FILTER(WHERE itemid<>220045) pulse FROM v GROUP BY stay_id,h), lagged AS (SELECT *,lag(hr) OVER(PARTITION BY stay_id ORDER BY h) prev_hr,lag(h) OVER(PARTITION BY stay_id ORDER BY h) prev_h FROM hours) SELECT stay_id, 1-count(hr)/24.0 hr_missing_fraction, avg(hr_sd) within_hour_hr_sd, avg(abs(hr-prev_hr)) FILTER(WHERE h-prev_h=1) hourly_hr_change, avg(abs(hr-pulse)) hr_pulse_disagreement, count(*) FILTER(WHERE hr IS NOT NULL AND pulse IS NOT NULL) hr_pulse_pairs FROM lagged GROUP BY stay_id'''
    r=con.execute(q,[str(ROOT/'data/raw/icu/chartevents.csv.gz')]).df(); con.close()
    r=d[['stay_id']].merge(r,on='stay_id',how='left',validate='one_to_one').drop(columns='stay_id'); r.index=d.index
    r['hr_missing_fraction']=r.hr_missing_fraction.fillna(1); r['hr_pulse_pairs']=r.hr_pulse_pairs.fillna(0); return r

def encode(train,others,cols,cats):
    nums=[c for c in cols if c not in cats]; cat=[c for c in cols if c in cats]
    def numeric(d): return d[nums].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    x=numeric(train); med=x.median().fillna(0); scaler=StandardScaler().fit(x.fillna(med))
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(train[cat].fillna('MISSING').astype(str)) if cat else None
    out=[]
    for d in [train,*others]:
        x=numeric(d); blocks=[scaler.transform(x.fillna(med)),x.isna().to_numpy(float)]
        if enc is not None: blocks.append(enc.transform(d[cat].fillna('MISSING').astype(str)))
        out.append(torch.tensor(np.column_stack(blocks),dtype=torch.float32))
    return out

RESP = ['rr_mean','rr_max','rr_sd','spo2_min','spo2_mean','fio2_max','sf_ratio_min','oxygen_support_max']

def respiratory_trends(d,mode):
    names=['rr','spo2','fio2']; cols=[f'resp_{n}_{k}' for n in names for k in ['recent_mean','early_late_change','slope']]
    if mode=='demo': return pd.DataFrame(np.nan,index=d.index,columns=cols)
    h=pd.read_csv(PROC/'hourly_vitals.csv',usecols=['stay_id','hour_bin',*names]); h=h[h.stay_id.isin(d.stay_id)]
    assert h.hour_bin.between(0,23).all() and not h.duplicated(['stay_id','hour_bin']).any()
    rows=[]
    for sid,g in h.groupby('stay_id'):
        row={'stay_id':sid}
        for n in names:
            v=g[['hour_bin',n]].dropna(); t=v.hour_bin.to_numpy(float); x=v[n].to_numpy(float); early=x[t<4]; late=x[t>=20]
            row[f'resp_{n}_recent_mean']=late.mean() if len(late) else np.nan
            row[f'resp_{n}_early_late_change']=late.mean()-early.mean() if len(late) and len(early) else np.nan
            row[f'resp_{n}_slope']=np.polyfit(t,x,1)[0] if len(t)>1 else np.nan
        rows.append(row)
    result=d[['stay_id']].merge(pd.DataFrame(rows,columns=['stay_id',*cols]),on='stay_id',how='left',validate='one_to_one').drop(columns='stay_id'); result.index=d.index; return result

class Net(nn.Module):
    def __init__(self,h,r,o,s,adaptive):
        super().__init__(); self.adaptive=adaptive
        self.hr=nn.Sequential(nn.Linear(h,32),nn.ReLU(),nn.Dropout(.2)); self.rh=nn.Sequential(nn.Linear(r,16),nn.ReLU()); self.other=nn.Sequential(nn.Linear(o,32),nn.ReLU(),nn.Dropout(.2)); self.gate=nn.Sequential(nn.Linear(r+s,16),nn.ReLU(),nn.Linear(16,32)); nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)
        self.resp=nn.Sequential(nn.Linear(s,16),nn.ReLU()); self.head=nn.Sequential(nn.Linear(96,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,1))
    def forward(self,h,r,o,s):
        gate_input=torch.cat([r,s if self.adaptive=='resp' else torch.zeros_like(s)],1)
        g=2*torch.sigmoid(self.gate(gate_input)) if self.adaptive!='fixed' else torch.ones((len(h),32),device=h.device)
        return self.head(torch.cat([self.hr(h)*g,self.rh(r),self.other(o),self.resp(s)],1)).flatten(),g

def fit(blocks,y,a,adaptive,penalty,seed,epochs):
    torch.manual_seed(seed); net=Net(*[b.shape[1] for b in blocks],adaptive); opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    Y=torch.tensor(y,dtype=torch.float32); A=torch.tensor(a); rng=torch.Generator().manual_seed(seed)
    # Fixed, predefined soft AF false-positive/negative penalty. Not an exact FPR constraint.
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(Y),generator=rng).split(256):
            l=Y[idx]; af=A[idx]==1; logits,_=net(*[b[idx] for b in blocks]); p=logits.sigmoid(); loss=nn.functional.binary_cross_entropy_with_logits(logits,l)
            if penalty:
                neg=af&(l==0); pos=af&(l==1)
                if neg.any(): loss=loss+.15*p[neg].mean()
                if pos.any(): loss=loss+.30*(1-p[pos]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

def predict(net,b):
    with torch.no_grad(): l,g=net(*b); return l.sigmoid().numpy(),g.mean(1).numpy()

def threshold(y,a,p,target):
    def t(mask,s): return np.sort(p[mask])[::-1][int(np.ceil(s*mask.sum()))-1]
    return min(t(y==1,.8),t((y==1)&(a==1),target))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['demo','full'],required=True); ap.add_argument('--folds',type=int,default=5); ap.add_argument('--repeats',type=int,default=2); ap.add_argument('--epochs',type=int,default=35); ap.add_argument('--all-patients',action='store_true'); args=ap.parse_args(); torch.set_num_threads(2)
    mode=args.mode; ready=PROC/'model_ready'/mode; meta=json.loads((ready/'execution_metadata.json').read_text()); assert meta['mode']==mode and meta['synthetic_data']==(mode=='demo')
    cfg=json.loads((ROOT/'feature_config.json').read_text()); d=pd.read_csv(ready/'synthetic_test_dataset.csv' if mode=='demo' else PROC/'final_dataset.csv'); split=pd.read_csv(ready/'split_assignments.csv'); assert d.subject_id.is_unique and split.subject_id.is_unique
    if not args.all_patients: split=split[split.split!='test']
    d=d.merge(split[['subject_id','split']],on='subject_id',validate='one_to_one'); assert len(d)==len(split); d=d.reset_index(drop=True)
    y=d[cfg['target']].to_numpy(int); a=d.af_status.to_numpy(int); assert set(np.unique(y))=={0,1} and set(np.unique(a))=={0,1}
    rel=reliability(d,mode); print('Reliability coverage:',rel.notna().mean().to_dict(),flush=True); d=pd.concat([d,rel],axis=1)
    # Existing HR variability measures supplement newly extracted reliability signals.
    trend=respiratory_trends(d,mode); print('Respiratory trend coverage:',trend.notna().mean().to_dict(),flush=True); d=pd.concat([d,trend],axis=1); blocks=[cfg['gated_hr_features'],cfg['gated_context_features']+['hr_sd','hr_iqr']+rel.columns.tolist(),[c for c in cfg['gated_other_features'] if c not in RESP],RESP+trend.columns.tolist()]; cats=cfg['categorical_features']; strat=2*a+y; rows=[]; predictions=[]
    models=[('fixed_af_loss','fixed',True),('reliability_af_loss','reliability',True),('respiratory_bce','resp',False),('respiratory_af_loss','resp',True)]
    for i,(dev,test) in enumerate(RepeatedStratifiedKFold(n_splits=args.folds,n_repeats=args.repeats,random_state=42).split(d,strat)):
        repeat=i//args.folds; fold=i%args.folds; seed=42+i; tr,val=train_test_split(dev,test_size=.25,stratify=strat[dev],random_state=seed)
        enc=[encode(d.iloc[tr],[d.iloc[val],d.iloc[test]],c,cats) for c in blocks]; train,valid,testing=[[b[j] for b in enc] for j in range(3)]
        for name,adaptive,penalty in models:
            net=fit(train,y[tr],a[tr],adaptive,penalty,seed,args.epochs); vp,_=predict(net,valid); tp,g=predict(net,testing)
            for target in [.8,.9]:
                t=threshold(y[val],a[val],vp,target); pred=tp>=t
                # Comparator: separately calibrated AF/non-AF thresholds, both fit on inner validation.
                thresholds=[np.sort(vp[(a[val]==k)&(y[val]==1)])[::-1][int(np.ceil((target if k==1 else .8)*sum((a[val]==k)&(y[val]==1))))-1] for k in [0,1]]
                for policy,pr in [('global',pred),('group_specific',tp>=np.asarray(thresholds)[a[test]])]:
                    for group,mask in [('AF',a[test]==1),('Overall',np.ones(len(test),bool)),('Non-AF',a[test]==0)]:
                        yy=y[test][mask]; pp=pr[mask]; score=tp[mask]; rows.append(dict(repeat=repeat,fold=fold,seed=seed,model=name,policy=policy,target=target,group=group,tp=int(sum(pp&(yy==1))),fp=int(sum(pp&(yy==0))),fn=int(sum(~pp&(yy==1))),tn=int(sum(~pp&(yy==0))),auroc=roc_auc_score(yy,score),auprc=average_precision_score(yy,score),mean_gate=float(g[mask].mean())))
            print(f'Repeat {repeat+1} fold {fold+1}: {name} complete',flush=True)
    out=ROOT/'results'/'v2'/mode/('respiratory_gate_cv_all_exploratory' if args.all_patients else 'respiratory_gate_cv_development'); out.mkdir(parents=True,exist_ok=True)
    r=pd.DataFrame(rows); r.to_csv(out/'fold_metrics.csv',index=False); keys=['repeat','model','policy','target','group']; s=r.groupby(keys).agg(tp=('tp','sum'),fp=('fp','sum'),fn=('fn','sum'),tn=('tn','sum'),mean_fold_auroc=('auroc','mean'),mean_fold_auprc=('auprc','mean'),mean_fold_gate=('mean_gate','mean')).reset_index(); s['sensitivity']=s.tp/(s.tp+s.fn); s['fpr']=s.fp/(s.fp+s.tn); s['false_alarms_per_true_alarm']=s.fp/s.tp.replace(0,np.nan); s.to_csv(out/'pooled_per_repeat.csv',index=False); summary=s.groupby(keys[1:])[['sensitivity','fpr','false_alarms_per_true_alarm','mean_fold_auroc','mean_fold_auprc','mean_fold_gate']].agg(['mean','std']); summary.to_csv(out/'repeat_summary.csv'); print(s[s.group=='AF'].to_string(index=False)); print('Saved:',out,'; repeated folds are dependent; no independent confirmation.')
if __name__=='__main__': main()
