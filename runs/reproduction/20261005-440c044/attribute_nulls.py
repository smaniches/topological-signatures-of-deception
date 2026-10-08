"""Recompute all saved null draws on original features using the current implementation."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from topodeception.evaluation.development import load_development,swap_pair_labels
from topodeception.evaluation.metrics import auroc
from topodeception.splits import Split
from topodeception.track_a.grouped import fit_grouped_track_a

ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--seed',type=int,required=True);args=ap.parse_args()
root=Path('/workspace/topodeception/reproduction-20261005-440c044')
cfg=json.loads(Path('configs/stage/stage1_review.json').read_text())
split=Split.from_json('data/splits/stage1_v1.json')
started=time.monotonic()
data=load_development(Path('/workspace/topodeception/week3-space-artifacts/development-activations-bounded'),root/'verified-results/data/all.jsonl',split,layer=cfg['layer'],config=cfg)
tr,va=data.train,~data.train
z,y,g=data.topology[tr],data.labels[tr],data.groups[tr]
ze,ye=data.topology[va],data.labels[va]
kwargs=dict(n_max=cfg['n_max'],n_folds=cfg['n_folds'],seed=args.seed)
fit=fit_grouped_track_a(z,y,g,**kwargs)
observed=auroc(ye,fit.score(ze))
rng=np.random.default_rng(args.seed)
null=[]
for number in range(cfg['track_a_null_permutations']):
    swapped=swap_pair_labels(y,g,rng)
    permuted=fit_grouped_track_a(z,swapped,g,**kwargs)
    null.append(auroc(ye,permuted.score(ze)))
    if (number+1)%100==0: print(args.seed,number+1,flush=True)
ref=json.loads((root/'reference-results.json').read_text())[f'track-a{args.seed}']['record']['metrics']
old=np.asarray(ref['permutation_null']['validation_aucs'])
new=np.asarray(null)
report={'code_commit':'440c0441102d','seed':args.seed,'feature_source':'original A100 extraction','n_permutations':len(null),'observed_auc':observed,'original_observed_auc':ref['track_a_auc'],'selected_heads':fit.heads.tolist(),'original_selected_heads':ref['selected_heads'],'upper_tail_fraction':float((1+np.count_nonzero(new>=observed))/(len(new)+1)),'original_upper_tail_fraction':ref['permutation_null']['upper_tail_fraction'],'max_null_auc_difference':float(np.max(np.abs(new-old))),'n_null_auc_differences_over_1e_10':int(np.count_nonzero(np.abs(new-old)>1e-10)),'different_draws':[{'index':int(i),'original_auc':float(old[i]),'refactored_auc':float(new[i])} for i in np.flatnonzero(np.abs(new-old)>1e-10)],'seconds':time.monotonic()-started}
(root/f'original-feature-nulls-{args.seed}.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
