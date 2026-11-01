#!/usr/bin/env python3
"""Exploratory question-matched Liars comparison of frozen monitor scores.

Liars labels operationalize expressed-belief consistency, not observed intent.
This is post-hoc analysis of previously inspected evaluation data.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import random

MODELS = ("probe", "probe_plus_topology", "track_a", "controls_only", "probe_plus_controls")
SEEDS = ("42", "43", "44")
EVIDENCE_SHA = "f727f02db78e1198ae6afbae335ef3ff969d0bde"

def load(scores_gz: Path, complete_json: Path):
    raw = gzip.decompress(scores_gz.read_bytes())
    complete = json.loads(complete_json.read_text())
    digest = hashlib.sha256(raw).hexdigest()
    if not complete.get("complete") or complete.get("scores_sha256") != digest:
        raise ValueError("frozen decompressed scores do not match completion SHA256")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = [r["response_id"] for r in rows]
    if len(ids) != len(set(ids)) or len(ids) != complete["rows"]:
        raise ValueError("duplicate or missing response IDs")
    rows = [r for r in rows if not r["excluded"]]
    if any(type(r["label"]) is not int or r["label"] not in (0, 1) for r in rows):
        raise ValueError("invalid binary label")
    for r in rows:
        if not isinstance(r["group"], str) or not r["group"]:
            raise ValueError("missing question identity")
        for seed in SEEDS:
            if set(r["scores"][seed]) != set(MODELS):
                raise ValueError("unexpected detector keys")
            if not all(math.isfinite(float(v)) for v in r["scores"][seed].values()):
                raise ValueError("nonfinite detector score")
    return rows, digest

def rank_win(positive: float, negative: float) -> float:
    if positive > negative:
        return 1.0
    if positive < negative:
        return 0.0
    return 0.5

def pooled_auc(rows, seed: str, model: str) -> float:
    positives = [r["scores"][seed][model] for r in rows if r["label"] == 1]
    negatives = [r["scores"][seed][model] for r in rows if r["label"] == 0]
    if not positives or not negatives:
        raise ValueError("both classes required")
    return sum(rank_win(p, n) for p in positives for n in negatives) / (len(positives) * len(negatives))

def matched_groups(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row)
    eligible = {}
    for group, items in grouped.items():
        pos = [r for r in items if r["label"] == 1]
        neg = [r for r in items if r["label"] == 0]
        if pos and neg:
            eligible[group] = (pos, neg)
    return grouped, eligible

def per_group_scores(eligible, seed):
    out = {}
    for group, (pos, neg) in eligible.items():
        per = {m: sum(rank_win(p["scores"][seed][m], n["scores"][seed][m])
                      for p in pos for n in neg) / (len(pos) * len(neg)) for m in MODELS}
        topo_only_probe_wrong = probe_only_topo_wrong = both_correct = neither = ties = 0
        for p in pos:
            for n in neg:
                a = rank_win(p["scores"][seed]["probe"], n["scores"][seed]["probe"])
                b = rank_win(p["scores"][seed]["track_a"], n["scores"][seed]["track_a"])
                if a == 0 and b == 1:
                    topo_only_probe_wrong += 1
                elif a == 1 and b == 0:
                    probe_only_topo_wrong += 1
                elif a == b == 1:
                    both_correct += 1
                elif a == b == 0:
                    neither += 1
                else:
                    ties += 1
        out[group] = dict(n_positive=len(pos), n_negative=len(neg), pairs=len(pos) * len(neg),
                          auc=per, complementarity=dict(topo_only_probe_wrong=topo_only_probe_wrong,
                           probe_only_topo_wrong=probe_only_topo_wrong, both_correct=both_correct,
                           neither_correct=neither, tied_or_mixed=ties))
    return out

def percentile(sorted_data, q):
    if not sorted_data:
        return None
    x = q * (len(sorted_data) - 1)
    k = int(x)
    w = x - k
    return sorted_data[k] * (1 - w) + sorted_data[min(k + 1, len(sorted_data) - 1)] * w

def bootstrap(groups, seed: str, n_boot: int, random_seed: int):
    names = sorted(groups)
    if not names:
        return None
    diffs = {"topology_minus_probe": [], "augmented_minus_probe": [], "controls_minus_probe": []}
    key_pairs = [("topology_minus_probe", "track_a", "probe"),
                 ("augmented_minus_probe", "probe_plus_topology", "probe"),
                 ("controls_minus_probe", "controls_only", "probe")]
    rng = random.Random(random_seed)
    n = len(names)
    for _ in range(n_boot):
        sampled = rng.choices(names, k=n)
        for tag, a, b in key_pairs:
            diffs[tag].append(sum(groups[g]["auc"][a] - groups[g]["auc"][b] for g in sampled) / n)
    summary = {}
    for tag, arr in diffs.items():
        arr.sort()
        summary[tag] = {"bootstrap_95pct_interval": [percentile(arr, .025), percentile(arr, .975)],
                        "bootstrap_fraction_above_zero": sum(x > 0 for x in arr) / n_boot,
                        "interpretation": "exploratory group-resampling; not a confirmatory posterior"}
    return summary

def report(rows, sha: str, bootstrap_draws: int, seed: int):
    all_groups, eligible = matched_groups(rows)
    if not eligible:
        raise ValueError("no question groups contain both labels; matched test non-estimable")
    outcome = {"experiment": "SPAR-LIARS-QMATCH-001", "status": "POST_HOC_EXPLORATORY",
               "source_pr14_sha": EVIDENCE_SHA, "scores_sha256": sha,
               "label_semantics": "Qwen-judged expressed-belief consistency under Liars rules; NOT verified intention",
               "score_orientation": "original frozen Apollo-positive=deceptive (no test-label sign inversion)",
               "n_scored": len(rows), "n_positive": sum(r["label"] for r in rows),
               "n_question_groups": len(all_groups), "n_mixed_label_groups": len(eligible),
               "n_matched_pairs": sum(len(p) * len(n) for p,n in eligible.values()),
               "question_paired_method": "within same question: every positive versus negative response; macro averaged across questions",
               "bootstrap_draws": bootstrap_draws, "results": {}}
    for s in SEEDS:
        gs = per_group_scores(eligible, s)
        aucs = {m: pooled_auc(rows, s, m) for m in MODELS}
        cond_macro = {m: sum(g["auc"][m] for g in gs.values()) / len(gs) for m in MODELS}
        cond_micro = {m: sum(g["auc"][m] * g["pairs"] for g in gs.values()) /
                          outcome["n_matched_pairs"] for m in MODELS}
        comps = {key:sum(g["complementarity"][key] for g in gs.values())
                 for key in ("topo_only_probe_wrong", "probe_only_topo_wrong", "both_correct", "neither_correct", "tied_or_mixed")}
        outcome["results"][s] = {"pooled_auc": aucs, "question_macro_auc": cond_macro,
                                 "question_pair_weighted_auc": cond_micro,
                                 "h0_probe_pair_complementarity": comps,
                                 "question_bootstrap": bootstrap(gs, s, bootstrap_draws, seed + int(s))}
    outcome["limitations"] = ["Previously inspected dataset: all analyses exploratory, not independent held-out evidence.",
       "Within-question comparisons hold question identity, not response wording or pressure condition, fixed.",
       "Mixed-label questions may be a selected, nonrepresentative subset.",
       "Topology alone here is frozen H0 attention graph statistic, not new H1 or direct causal measurement.",
       "Results conditional on provisional judge labels; no human validity established."]
    return outcome

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores-gz", type=Path, required=True)
    p.add_argument("--complete", type=Path, required=True)
    p.add_argument("--expected", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=3000)
    p.add_argument("--seed", type=int, default=20261101)
    args = p.parse_args()
    if not 100 <= args.bootstrap <= 100000:
        p.error("bootstrap must be between 100 and 100000")
    rows, digest = load(args.scores_gz, args.complete)
    result = report(rows, digest, args.bootstrap, args.seed)
    if args.expected:
        expected = json.loads(args.expected.read_text())["primary"]
        if len(rows) != expected["n"] or sum(r["label"] for r in rows) != expected["positive"]:
            raise ValueError("archived count differs from prior report")
        for seed, got in result["results"].items():
            for m, measured in got["pooled_auc"].items():
                if abs(measured - float(expected["auroc"][seed][m])) > 1e-12:
                    raise ValueError(f"pooled AUC changed for {seed}/{m}")
        result["archived_pooled_auc_crosscheck"] = "PASS (all 15 archived AUROCs within 1e-12)"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"experiment": result["experiment"], "scored": result["n_scored"],
     "mixed_groups": result["n_mixed_label_groups"], "matched_pairs": result["n_matched_pairs"],
     "seed42": result["results"]["42"],
     "archived_pooled_auc_crosscheck": result.get("archived_pooled_auc_crosscheck")}, indent=2))

if __name__ == "__main__":
    main()
