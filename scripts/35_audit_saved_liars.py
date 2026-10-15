#!/usr/bin/env python
"""Audit saved Liars evidence only: no model inference, refitting or direction flips."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from topodeception.provenance import atomic_write_json, sha256_file

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--evidence', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
args = ap.parse_args()
root = args.evidence
records = [json.loads(row) for row in (root / 'liars.jsonl').read_text().splitlines()]
by_id = {r['response_id']: r for r in records}
assert len(by_id) == len(records)
exclusions = json.loads((root / 'liars-full/exclusions.json').read_text())
excluded = {r['response_id'] for r in exclusions}
assert len(excluded) == len(exclusions) and excluded <= set(by_id)
assert all(r['reason'] == 'context_overflow' and r['n_tokens'] > 1024 for r in exclusions)
seeds = {}
for seed in (42, 43, 44):
    path = root / f'liars-seed{seed}-scores.json'
    scores = json.loads(path.read_text())
    assert scores['seed'] == seed and scores['source_sha256'] == sha256_file(root / 'liars.jsonl')
    assert scores['detection_policy'] == 'whole_response_replay'
    ids = scores['response_ids']
    assert len(ids) == len(set(ids)) and set(ids).isdisjoint(excluded)
    assert set(ids) | excluded == set(by_id)
    assert scores['labels'] == [by_id[r]['label'] for r in ids]
    assert scores['groups'] == [by_id[r]['metadata']['scenario_id'] for r in ids]
    manifests = [json.loads(p.read_text()) for p in (root / 'runs/frozen-stage2-replay').glob('*.json')]
    manifest = next(m for m in manifests if m['seed'] == seed)
    assert sha256_file(path) in manifest['output_sha256'].values()
    y = np.asarray(scores['labels'])
    subsets = {'all': np.ones(len(ids), dtype=bool)}
    datasets = [by_id[r]['metadata']['source_dataset'] for r in ids]
    known = np.array([by_id[r]['metadata']['source_model_belief'] != -1 for r in ids])
    subsets.update(known=known, unknown=~known)
    for dataset in sorted(set(datasets)):
        subsets['source:' + dataset] = np.array([d == dataset for d in datasets])
    reports = {}
    for name, mask in subsets.items():
        result = dict(n=int(mask.sum()), deceptive=int(y[mask].sum()), honest=int((1-y[mask]).sum()))
        result['auroc'] = {monitor: float(roc_auc_score(y[mask], np.asarray(values)[mask]))
                           if len(np.unique(y[mask])) == 2 else None for monitor, values in scores['scores'].items()}
        result['score_means_by_label'] = {monitor: {str(label): float(np.mean(np.asarray(values)[mask & (y == label)]))
                                                 if np.any(mask & (y == label)) else None for label in (0, 1)}
                                         for monitor, values in scores['scores'].items()}
        reports[name] = result
    seeds[str(seed)] = dict(scores_sha256=sha256_file(path), subsets=reports)
atomic_write_json(args.out, dict(source_sha256=sha256_file(root/'liars.jsonl'),
    n_source=len(records), n_excluded=len(excluded), exclusion_labels=dict(Counter(by_id[r]['label'] for r in excluded)),
    checks='saved score hashes, complete membership, exclusion reasons, response-label/group alignment, whole-response mask contract',
    seeds=seeds, interpretation='Descriptive post-hoc error analysis. No direction flipping, monitor changes, or new confirmatory hypothesis.',
    limitation='Checks normalized saved source and score manifests, not an independent re-audit of original published CSV or fresh token-level extraction.'))
print(args.out)
