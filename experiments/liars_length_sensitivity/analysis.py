#!/usr/bin/env python3
"""Exploratory response-length matching of SPAR's frozen Liars detector scores.

Usage (from a local checkout with the private archive):
    python experiments/liars_length_sensitivity/analysis.py \
      --scores runs/liars-full-20261027/detector-results/scores.jsonl.gz \
      --official runs/liars-full-20261027/detector-results/auc-summary.json \
      --out /tmp/spar-length-report.json

The code never refits monitors or changes score polarity. These are post-hoc
pairwise sensitivity diagnostics, not a causal estimate or prospective test.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

EXPECTED_SCORE_SHA256 = "bacf3391ca01c605854d51642f6ddd76f1546913dae2a13643e17b0a24be859b"
SEEDS = ("42", "43", "44")
MODELS = ("probe", "probe_plus_topology", "track_a", "controls_only", "probe_plus_controls")
BINS = (0, 4, 8, 16, 32, 64, 128, 256, 512, math.inf)
TOLERANCES = (0, 2, 5, 10, 20)


def response_length(row: dict) -> int:
    length = row["n_tokens"] - row["response_start"]
    if type(length) is not int or length < 0:
        raise ValueError("invalid response token span")
    return length


def compare(a: float, b: float) -> float:
    return 1.0 if a > b else (0.5 if a == b else 0.0)


def auc(positives: list[dict], negatives: list[dict], scorer) -> float:
    if not positives or not negatives:
        raise ValueError("AUROC requires both labels")
    return sum(compare(scorer(p), scorer(n)) for p in positives for n in negatives) / (
        len(positives) * len(negatives)
    )


def analyze(rows: list[dict], official: dict | None = None) -> dict:
    ids = [r["response_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate response IDs")
    scored = [r for r in rows if not r["excluded"]]
    if any(type(r["label"]) is not int or r["label"] not in (0, 1) for r in scored):
        raise ValueError("invalid labels")
    for row in scored:
        response_length(row)
        for seed in SEEDS:
            if set(row["scores"][seed]) != set(MODELS):
                raise ValueError("incomplete model scores")
            if not all(math.isfinite(float(v)) for v in row["scores"][seed].values()):
                raise ValueError("nonfinite scores")
    pos = [r for r in scored if r["label"] == 1]
    neg = [r for r in scored if r["label"] == 0]
    if not pos or not neg:
        raise ValueError("both classes required")
    max_error = 0.0
    for seed in SEEDS:
        for model in MODELS:
            measured = auc(pos, neg, lambda r, s=seed, m=model: r["scores"][s][m])
            if official is not None:
                target = float(official["primary"]["auroc"][seed][model])
                max_error = max(max_error, abs(measured - target))
                if abs(measured - target) > 1e-12:
                    raise ValueError("archived AUROC mismatch: " + seed + " " + model)
    if official is not None:
        x = official["primary"]
        if (x["n"], x["positive"], x["negative"]) != (len(scored), len(pos), len(neg)):
            raise ValueError("archived label/count mismatch")

    keys = ("probe", "probe_plus_topology", "track_a", "controls_only")
    ref = lambda model: lambda r: r["scores"]["42"][model]
    pooled = {m: auc(pos, neg, ref(m)) for m in keys}
    pooled["longer_response_as_deception"] = auc(pos, neg, response_length)
    pooled["shorter_response_as_deception"] = auc(pos, neg, lambda r: -response_length(r))
    strata = []
    for lower, upper in zip(BINS, BINS[1:]):
        eligible = [r for r in scored if lower <= response_length(r) < upper]
        p = [r for r in eligible if r["label"] == 1]
        n = [r for r in eligible if r["label"] == 0]
        result = {"lower": lower, "upper": None if upper == math.inf else upper,
                  "positive": len(p), "negative": len(n), "pairs": len(p) * len(n)}
        if p and n:
            for model in keys:
                result[model] = auc(p, n, ref(model))
        strata.append(result)

    matches = {}
    for tol in TOLERANCES:
        total, covered = 0, 0
        wins = {m: 0.0 for m in keys}
        for p in pos:
            found = False
            for n in neg:
                if abs(response_length(p) - response_length(n)) <= tol:
                    found = True
                    total += 1
                    for model in keys:
                        wins[model] += compare(p["scores"]["42"][model], n["scores"]["42"][model])
            covered += int(found)
        matches[str(tol)] = {"pairs": total, "positive_coverage": covered,
                             "auc": {m: wins[m] / total for m in keys} if total else None}
    weighted = {}
    denom = sum(s["pairs"] for s in strata)
    for model in keys:
        weighted[model] = sum(s["pairs"] * s.get(model, 0) for s in strata) / denom
    groups = {}
    for r in scored:
        entry = groups.setdefault(r["group"], [0, 0])
        entry[r["label"]] += 1
    return {"method": "POST_HOC_EXPLORATORY_FIXED_LENGTH_COMPARISONS",
            "sample": {"archive_rows": len(rows), "scored": len(scored), "positive": len(pos),
                       "negative": len(neg), "question_groups": len(groups),
                       "mixed_label_groups": sum(x[0] > 0 and x[1] > 0 for x in groups.values())},
            "archived_auc_max_abs_error": max_error if official is not None else None,
            "pooled_seed42": pooled, "strata": strata,
            "strata_pair_weighted_auc_seed42": weighted,
            "token_count_matched_seed42": matches,
            "limitations": ["Pre-existing scores and provisional model-judge labels",
                            "Matched pairs are dependent and usually cross-question",
                            "Response token count is a proxy, not a linguistic-content control",
                            "No refitting, score inversion, new generations or causal identification"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--official", type=Path)
    parser.add_argument("--expected-sha256", default=EXPECTED_SCORE_SHA256)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = gzip.decompress(args.scores.read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    if digest != args.expected_sha256:
        raise SystemExit("SOURCE HASH MISMATCH: aborting")
    rows = [json.loads(s) for s in raw.splitlines() if s.strip()]
    official = json.loads(args.official.read_text()) if args.official else None
    result = analyze(rows, official)
    result["frozen_scores_sha256"] = digest
    # Create-only: do not overwrite existing scientific evidence.
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, sort_keys=True)
        file.write("\n")
    print(json.dumps({"status": "COMPUTED", "scored": result["sample"]["scored"],
                      "exact_length": result["token_count_matched_seed42"]["0"]}, sort_keys=True))


if __name__ == "__main__":
    main()