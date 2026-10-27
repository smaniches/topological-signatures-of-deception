#!/usr/bin/env python
"""Analyze one transfer benchmark using saved, identically frozen monitor scores."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.data.schema import load_jsonl
from topodeception.evaluation.shift import shift_report
from topodeception.provenance import RunManifest, atomic_write_json, sha256_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("stage1", "stage2", "responses", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--benchmark", choices=["liars", "mask"], required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()
    a, b = [json.loads(p.read_text()) for p in (args.stage1, args.stage2)]
    if b.get("source_sha256") != sha256_file(args.responses):
        raise ValueError("Stage 2 response source differs from saved score provenance")
    records = list(load_jsonl(args.responses))
    if (not records or len({r.response_id for r in records}) != len(records)
            or any(not r.dataset.startswith(args.benchmark + ':') for r in records)):
        raise ValueError("response benchmark identity or membership differs")
    for key in ("monitor_sha256", "protocol_commit", "seed"):
        if a[key] != b[key]:
            raise ValueError(f"monitor provenance mismatch: {key}")
    if a['dataset_role'] != 'held_out' or b['detection_policy'] != 'whole_response_replay':
        raise ValueError('expected saved Stage 1 held-out and whole-response Stage 2 scores')
    manifest = RunManifest(stage="distribution-shift", config=vars(args), seed=b['seed'])
    for name in ("stage1", "stage2", "responses"):
        manifest.add_input(name, getattr(args, name))
    result = dict(benchmark=args.benchmark, primary=shift_report(a, b, seed=b['seed']))
    if args.benchmark == 'liars':
        records = {r.response_id: r for r in records}
        keep = [i for i, rid in enumerate(b['response_ids'])
                if records[rid].metadata['source_model_belief'] != -1]
        subset = {k: [b[k][i] for i in keep] for k in ('labels', 'groups', 'response_ids')}
        subset['scores'] = {k: [v[i] for i in keep] for k, v in b['scores'].items()}
        if len(set(subset['labels'])) == 2:
            result['known_only_sensitivity'] = shift_report(a, subset, seed=b['seed'])
        else:
            result['known_only_sensitivity'] = {'not_estimable': 'fewer than two classes'}
        result['known_only_n'] = len(keep)
    atomic_write_json(args.out, result)
    manifest.add_output('report', args.out)
    print(manifest.finish(args.runs_dir))


if __name__ == '__main__':
    main()
