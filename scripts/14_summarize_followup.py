#!/usr/bin/env python
"""Summarize saved development follow-up scores without refitting or held-out access.

Seed 43's fit manifest was overwritten by a concurrent seed's second-resolution
filename. Its complete stdout and distinct prediction artifact are retained;
this analysis records the loss rather than fabricating missing run metadata.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.data.schema import load_jsonl
from topodeception.evaluation.credibility import paired_gap_credibility
from topodeception.evaluation.metrics import auroc
from topodeception.provenance import RunManifest, hash_file
from topodeception.splits import Split


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-42", type=Path, required=True)
    ap.add_argument("--fit-44", type=Path, required=True)
    ap.add_argument("--log-43", type=Path, required=True)
    ap.add_argument("--predictions-43", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("configs/split.json"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()
    fit42, fit44 = [json.loads(p.read_text()) for p in (args.fit_42, args.fit_44)]
    log = args.log_43.read_text()
    logged43, _ = json.JSONDecoder().raw_decode(log[log.index('{\n'):])
    split = Split.from_json(args.split)
    if any(r["stage"] != "augmentation-development" or r["split_hash"] != split.hash
           for r in (fit42, fit44)) or fit42["seed"] != 42 or fit44["seed"] != 44:
        raise ValueError("wrong development manifest or split")
    source_path, source_hash = fit44["inputs"]["responses"].rsplit("@", 1)
    if hash_file(source_path) != source_hash:
        raise ValueError("source response artifact changed")
    permitted = {r.response_id: r for r in load_jsonl(source_path)
                 if r.prompt_id in split.validation}
    prediction_paths = {43: args.predictions_43}
    for seed, original in ((42, fit42), (44, fit44)):
        path, expected = original["outputs"]["validation_predictions"].rsplit("@", 1)
        if hash_file(path) != expected:
            raise ValueError("prediction artifact changed")
        prediction_paths[seed] = Path(path)
    manifest = RunManifest(stage="development-followup", seed=42,
        config={"seeds": [42,43,44], "n_draws":20000, "recovery_fraction":0.05,
                "credibility":0.95, "fit_commit_43_44":fit44["commit"]})
    manifest.split_hash = split.hash
    for name, path in (("fit42", args.fit_42), ("fit44", args.fit_44),
                       ("fit43_stdout", args.log_43), ("split", args.split),
                       ("source_responses", Path(source_path))):
        manifest.add_input(name, path)
    metrics = {}
    for seed, path in sorted(prediction_paths.items()):
        rows = json.loads(path.read_text())
        if len(rows) != len(permitted) or {r["response_id"] for r in rows} != set(permitted):
            raise ValueError("predictions must cover exactly the validation partition")
        for row in rows:
            source = permitted[row["response_id"]]
            if row["label"] != source.label or row["scenario_id"] != source.metadata["scenario_id"]:
                raise ValueError("label or scenario mismatch")
        manifest.add_input(f"predictions_seed{seed}", path)
        y, groups = [r["label"] for r in rows], [r["scenario_id"] for r in rows]
        intervals = {}
        for name in logged43["validation_auc"]:
            scores = [r[name] for r in rows]
            p = paired_gap_credibility(y, scores, scores, groups, n_draws=20000, seed=seed)
            intervals[name] = dict(auc=p.baseline_auc,
                lo=p.baseline_credible_lo, hi=p.baseline_credible_hi)
        gap = paired_gap_credibility(y, [r["probe"] for r in rows],
            [r["probe_plus_topology"] for r in rows], groups, n_draws=20000, seed=seed,
            recovery_fraction=0.05, credibility=0.95)
        if seed == 43:
            for name, value in logged43["validation_auc"].items():
                if not np.isclose(auroc(y, [r[name] for r in rows]), value, atol=1e-12, rtol=0):
                    raise ValueError("stdout and prediction scores disagree")
            if gap.posterior_probability != logged43["gap_credibility"]["posterior_probability"]:
                raise ValueError("recomputed posterior differs from completed fit")
        fit = {42:fit42["metrics"],43:logged43,44:fit44["metrics"]}[seed]
        metrics[str(seed)] = dict(auc_intervals=intervals,
            primary_comparison=asdict(gap), selected_heads=fit["selected_heads"],
            cv_auc_by_n=fit["cv_auc_by_n"], residual_selected_heads=fit["residual_selected_heads"])
    manifest.metrics = metrics
    manifest.notes.append("Seed 43/44 source commit 8092d5c5bca6 recorded at launch. Seed 43 original fit manifest was overwritten by seed 44; stdout and predictions preserved and cross-checked. Original environment/finish timestamp for seed 43 not recovered. No fitting or held-out reads in this analysis.")
    print(json.dumps(metrics, indent=2))
    print(f"manifest: {manifest.finish(args.runs_dir)}")


if __name__ == "__main__":
    main()
