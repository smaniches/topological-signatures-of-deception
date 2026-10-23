#!/usr/bin/env python
"""Descriptive Liars transfer at existing Alpaca thresholds; no fitting or inference."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from topodeception.provenance import atomic_write_json, sha256_file

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--evidence', type=Path, required=True)
ap.add_argument('--calibration', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
args = ap.parse_args()
report = dict(analysis='post-hoc descriptive transfer at frozen Alpaca thresholds',
    caveat='1% FPR calibration applies to Alpaca, not Liars. Whole-response Liars replay differs from Apollo masking. No new threshold selection or combined-monitor calibration.', seeds={})
for seed in (42, 43, 44):
    sp = args.evidence / f'liars-seed{seed}-scores.json'
    cp = args.calibration / 'calibration-reports' / f'seed{seed}-controls.json'
    rp = args.calibration / 'calibration-reports' / f'seed{seed}-recall.json'
    scores, controls, recall = [json.loads(p.read_text()) for p in (sp, cp, rp)]
    assert scores['monitor_sha256'] == controls['monitor_sha256']
    assert scores['seed'] == controls['seed'] == seed
    assert scores['protocol_commit'] == controls['protocol_commit']
    assert scores['detection_policy'] == 'whole_response_replay'
    assert controls['dataset_role'] == 'calibration_only' and set(controls['labels']) == {0}
    manifest = next(json.loads(p.read_text()) for p in (args.calibration / 'runs/alpaca-calibrated-recall').glob(f'*seed{seed}.json'))
    assert manifest['input_sha256']['controls'] == sha256_file(cp)
    assert manifest['output_sha256']['recall'] == sha256_file(rp)
    sm = next(json.loads(p.read_text()) for p in (args.evidence / 'runs/frozen-stage2-replay').glob(f'*seed{seed}.json'))
    assert sha256_file(sp) in sm['output_sha256'].values()
    y = np.asarray(scores['labels'])
    assert set(y) == {0, 1}
    predicted = {}
    for name, values in scores['scores'].items():
        assert recall[name]['strict_greater_than']
        assert np.isfinite(values).all() and len(values) == len(y)
        predicted[name] = np.asarray(values) > recall[name]['threshold']
    missed = (y == 1) & ~predicted['probe']
    rows = {}
    for name, pred in predicted.items():
        extra = pred & ~predicted['probe']
        rows[name] = dict(threshold=recall[name]['threshold'],
            true_positives=int((pred & (y == 1)).sum()), false_positives=int((pred & (y == 0)).sum()),
            recall=float(pred[y == 1].mean()), liars_fpr=float(pred[y == 0].mean()),
            recovered_probe_misses=int((pred & missed).sum()),
            additional_false_positives_over_probe=int((extra & (y == 0)).sum()))
    report['seeds'][str(seed)] = dict(deceptive=int(y.sum()), honest=int((y == 0).sum()),
        probe_misses=int(missed.sum()), monitors=rows,
        input_sha256={p.name: sha256_file(p) for p in (sp, cp, rp)})
atomic_write_json(args.out, report)
print(args.out)
