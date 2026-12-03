"""Descriptive AF ROC operating points; not validated deployment thresholds."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
MODELS=['baseline_xgboost','standard_mlp','weighted_mlp','rhythm_xgboost','rhythm_gated_nn','ungated_ablation']
def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['demo','full'],required=True); a=p.parse_args()
    base=ROOT/'results'/a.mode; out=ROOT/'results'/'v2'/a.mode/'matched_sensitivity'; out.mkdir(parents=True,exist_ok=True)
    rows=[]; reference=None
    for m in MODELS:
        d=pd.read_csv(base/m/'test_predictions.csv').sort_values('subject_id')
        keys=d[['subject_id','actual_outcome','af_status']].reset_index(drop=True)
        if not keys.subject_id.is_unique or not np.isfinite(d.predicted_probability).all(): raise ValueError(m+' invalid predictions')
        if reference is None: reference=keys
        elif not keys.equals(reference): raise ValueError(m+' cohort mismatch')
        af=d[d.af_status==1]; y=af.actual_outcome.to_numpy(); s=af.predicted_probability.to_numpy()
        for target in [.8,.9]:
            t=np.sort(s[y==1])[::-1][int(np.ceil(target*(y==1).sum()))-1]; pred=s>=t
            tp=int(sum(pred&(y==1))); fp=int(sum(pred&(y==0)))
            rows.append(dict(model=m,target_af_sensitivity=target,observed_af_sensitivity=tp/sum(y==1),af_fpr=fp/sum(y==0),af_false_positives=fp,af_true_positives=tp,af_false_negatives=int(sum(y==1)-tp),false_alarms_per_true_alarm=fp/tp,af_auroc=roc_auc_score(y,s),descriptive_test_threshold=t,overall_sensitivity_at_global_threshold=float((d.loc[d.actual_outcome==1,'predicted_probability']>=t).mean())))
    r=pd.DataFrame(rows); r.to_csv(out/'matched_sensitivity.csv',index=False); print(r.to_string(index=False)); print('DESCRIPTIVE TEST ROC ONLY; thresholds must not be deployed. Saved:',out)
if __name__=='__main__': main()
