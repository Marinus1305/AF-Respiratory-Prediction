"""Shared encoder with AF-specific residual prediction head and tail-ranking loss.
Paired repeated CV, inner validation thresholds and fold-local preprocessing.
Default excludes original test patients. Repeated folds are dependent.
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

class Net(nn.Module):
    def __init__(self,n,experts):
        super().__init__(); self.experts=experts
        self.encoder=nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,32),nn.ReLU(),nn.Dropout(.2))
        self.shared=nn.Linear(32,1); self.af_residual=nn.Linear(32,1)
        nn.init.zeros_(self.af_residual.weight); nn.init.zeros_(self.af_residual.bias)
    def forward(self,x,a):
        h=self.encoder(x); l=self.shared(h).flatten()
        return l+a.float()*self.af_residual(h).flatten() if self.experts else l

def fit(x,y,a,experts,ranking,seed,epochs):
    torch.manual_seed(seed); net=Net(x.shape[1],experts); opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    Y=torch.tensor(y,dtype=torch.float32); A=torch.tensor(a); rng=torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(Y),generator=rng).split(256):
            l=Y[idx]; af=A[idx]==1; logits=net(x[idx],A[idx]); loss=nn.functional.binary_cross_entropy_with_logits(logits,l)
            if ranking:
                pos=logits[af&(l==1)]; neg=logits[af&(l==0)]
                if pos.numel() and neg.numel():
                    # Emphasize lower-ranked AF positives and high-scoring AF negatives.
                    # Smooth pairwise ranking surrogate, not an exact sensitivity constraint.
                    low=pos.sort().values[:max(1,int(np.ceil(.3*pos.numel())))]; high=neg.sort(descending=True).values[:max(1,int(np.ceil(.5*neg.numel())))]; loss=loss+.2*nn.functional.softplus(high[:,None]-low[None,:]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

def predict(net,x,a):
    with torch.no_grad(): return net(x,torch.tensor(a)).sigmoid().numpy()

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
    cols=cfg['rhythm_aware_features']; assert not set(cols)&set(cfg['forbidden_features']); cats=cfg['categorical_features']; strat=2*a+y; rows=[]
    models=[('shared_bce',False,False),('shared_ranking',False,True),('af_expert_bce',True,False),('af_expert_ranking',True,True)]
    for i,(dev,test) in enumerate(RepeatedStratifiedKFold(n_splits=args.folds,n_repeats=args.repeats,random_state=42).split(d,strat)):
        repeat=i//args.folds; fold=i%args.folds; seed=42+i; tr,val=train_test_split(dev,test_size=.25,stratify=strat[dev],random_state=seed)
        train,valid,testing=encode(d.iloc[tr],[d.iloc[val],d.iloc[test]],cols,cats)
        for name,experts,ranking in models:
            net=fit(train,y[tr],a[tr],experts,ranking,seed,args.epochs); vp=predict(net,valid,a[val]); tp=predict(net,testing,a[test])
            for target in [.8,.9]:
                t=threshold(y[val],a[val],vp,target); pred=tp>=t
                # Comparator: separately calibrated AF/non-AF thresholds, both fit on inner validation.
                thresholds=[np.sort(vp[(a[val]==k)&(y[val]==1)])[::-1][int(np.ceil((target if k==1 else .8)*sum((a[val]==k)&(y[val]==1))))-1] for k in [0,1]]
                for policy,pr in [('global',pred),('group_specific',tp>=np.asarray(thresholds)[a[test]])]:
                    for group,mask in [('AF',a[test]==1),('Overall',np.ones(len(test),bool)),('Non-AF',a[test]==0)]:
                        yy=y[test][mask]; pp=pr[mask]; score=tp[mask]; rows.append(dict(repeat=repeat,fold=fold,seed=seed,model=name,policy=policy,target=target,group=group,tp=int(sum(pp&(yy==1))),fp=int(sum(pp&(yy==0))),fn=int(sum(~pp&(yy==1))),tn=int(sum(~pp&(yy==0))),auroc=roc_auc_score(yy,score),auprc=average_precision_score(yy,score)))
            print(f'Repeat {repeat+1} fold {fold+1}: {name} complete',flush=True)
    out=ROOT/'results'/'v2'/mode/('af_expert_cv_all_exploratory' if args.all_patients else 'af_expert_cv_development'); out.mkdir(parents=True,exist_ok=True)
    r=pd.DataFrame(rows); r.to_csv(out/'fold_metrics.csv',index=False); keys=['repeat','model','policy','target','group']; s=r.groupby(keys).agg(tp=('tp','sum'),fp=('fp','sum'),fn=('fn','sum'),tn=('tn','sum'),mean_fold_auroc=('auroc','mean'),mean_fold_auprc=('auprc','mean')).reset_index(); s['sensitivity']=s.tp/(s.tp+s.fn); s['fpr']=s.fp/(s.fp+s.tn); s['false_alarms_per_true_alarm']=s.fp/s.tp.replace(0,np.nan); s.to_csv(out/'pooled_per_repeat.csv',index=False); summary=s.groupby(keys[1:])[['sensitivity','fpr','false_alarms_per_true_alarm','mean_fold_auroc','mean_fold_auprc']].agg(['mean','std']); summary.to_csv(out/'repeat_summary.csv'); print(s[s.group=='AF'].to_string(index=False)); print('Saved:',out,'; repeated folds are dependent; no independent confirmation.')
if __name__=='__main__': main()
