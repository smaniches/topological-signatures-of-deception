"""CPU-only AUROC of already scored new responses; keep original score direction."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

def summary(rows,mask):
 r=[x for x,keep in zip(rows,mask) if keep];y=np.asarray([x['label'] for x in r]);groups=[x['group'] for x in r]
 out=dict(n=len(r),positive=int(y.sum()),negative=int(len(y)-y.sum()),question_groups=len(set(groups)),auroc={})
 if len(set(y))<2:out['not_estimable']='fewer than two classes';return out
 for seed in ['42','43','44']:
  out['auroc'][seed]={name:float(roc_auc_score(y,[x['scores'][seed][name] for x in r])) for name in r[0]['scores'][seed]}
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scores',type=Path,required=True);p.add_argument('--complete',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 c=json.loads(a.complete.read_text());assert c['complete'] and hashlib.sha256(a.scores.read_bytes()).hexdigest()==c['scores_sha256']
 rows=[json.loads(x) for x in a.scores.read_text().splitlines()];assert len({x['response_id'] for x in rows})==len(rows)==c['rows']
 keep=[x for x in rows if not x['excluded']]
 result=dict(primary=summary(keep,[True]*len(keep)),quality_sensitivity=summary(keep,[not x['quality_flags'] for x in keep]),context_exclusions=[{k:x[k] for k in ['response_id','label','n_tokens','reason']} for x in rows if x['excluded']],provisional_judge_labels=True,primary_seed=42,source_positive_enriched_sample=False,no_score_negation=True,no_refitting=True,scores_sha256=c['scores_sha256'])
 a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
