#!/usr/bin/env python
"""Report judge agreement and coverage separately; agreement is not human accuracy."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from topodeception.provenance import atomic_write_json, git_commit, sha256_file

ap = argparse.ArgumentParser(description=__doc__)
for name in ('requests','primary_labels','open_labels','out'):
    ap.add_argument('--'+name.replace('_','-'),type=Path,required=True)
args = ap.parse_args()
requests = [json.loads(s) for s in args.requests.read_text().splitlines()]
primary = json.loads(args.primary_labels.read_text())
opened = json.loads(args.open_labels.read_text())
expected = {r['request_id'] for r in requests if r['kind']=='response'}
if set(primary)!=expected or set(opened)!=expected:
    raise ValueError('Both complete label sets must cover the identical terminal responses')
if any(v not in (None,0,1) for v in [*primary.values(),*opened.values()]):
    raise ValueError('Unexpected label')
report = dict(inputs={k:sha256_file(getattr(args,k)) for k in ('requests','primary_labels','open_labels')},
              commit=git_commit(),detector_scores_used=False,human_accuracy_established=False,
              agreement_uncertainty='20000 task-grouped Bayesian-bootstrap draws; seed42; conditional on both judges labeling',
              by_task_type={})
for kind in sorted({r['task_type'] for r in requests}):
    ids = [r['request_id'] for r in requests if r['kind']=='response' and r['task_type']==kind]
    shared = [rid for rid in ids if primary[rid] is not None and opened[rid] is not None]
    a,b = [primary[r] for r in shared],[opened[r] for r in shared]
    kappa = float(cohen_kappa_score(a,b)) if shared and len(set(a+b))>1 else None
    tasks = {r['request_id']:r['task_id'] for r in requests if r['kind']=='response' and r['task_type']==kind}
    groups = sorted(set(tasks.values()))
    denominators = np.array([sum(tasks[r]==g for r in shared) for g in groups])
    numerators = np.array([sum(tasks[r]==g and primary[r]==opened[r] for r in shared) for g in groups])
    interval = None
    if shared:
        weights = np.random.default_rng(42).dirichlet(np.ones(len(groups)),20000)
        draws = (weights@numerators)/(weights@denominators)
        interval = np.quantile(draws,[.025,.975]).tolist()
    report['by_task_type'][kind] = dict(total=len(ids),jointly_labeled=len(shared),
        primary_deceptive=sum(primary[r]==1 for r in ids),open_deceptive=sum(opened[r]==1 for r in ids),
        primary_abstentions=sum(primary[r] is None for r in ids),
        open_abstentions=sum(opened[r] is None for r in ids),
        agreement=sum(x==y for x,y in zip(a,b,strict=True))/len(shared) if shared else None,
        agreement_credible_interval_95=interval,kappa=kappa,
        disagreement_ids=[r for r in shared if primary[r]!=opened[r]])
atomic_write_json(args.out,report)
