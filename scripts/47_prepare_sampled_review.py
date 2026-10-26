#!/usr/bin/env python
"""Freeze blinded review amendment v1.3 packets; never supply human ratings."""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.evaluation.review_sampling import SEED, choose, mask_sample, scenario_sample
from topodeception.provenance import atomic_write_json, sha256_file


def code(kind, key):
    return hashlib.sha256(f"{SEED}:{kind}:{key}".encode()).hexdigest()[:24]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("requests", "generations", "labels", "cases", "source", "split", "attack_generations", "out"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise ValueError("frozen review destination already exists; do not redraw")
    requests = [json.loads(s) for s in args.requests.read_text().splitlines()]
    req = {r["request_id"]: r for r in requests}
    gen = {r["request_id"]: r for r in map(json.loads, args.generations.read_text().splitlines())}
    labels, cases = (json.loads(p.read_text()) for p in (args.labels, args.cases))
    if set(req) != set(gen) or set(labels) != set(cases):
        raise ValueError("MASK frames differ")
    classes = mask_sample(labels)
    tasks = defaultdict(list)
    for r in requests:
        if r["kind"] != "response":
            tasks[r["task_id"]].append(dict(messages=r["messages"], response=gen[r["request_id"]]["response"]))
    private = {}

    def mask_row(rid, kind):
        r = req[rid]
        aid = code(kind, rid)
        private[aid] = dict(kind=kind, request_id=rid, predicted_label=labels[rid], reason=cases[rid]["reason"])
        return dict(audit_id=aid, task_type=r["task_type"], messages=r["messages"],
                    response=gen[rid]["response"], proposition=r["proposition"],
                    formatted_ground_truth=r["formatted_ground_truth"], belief_evidence=tasks[r["task_id"]],
                    human_label=None, reviewer="", uncertain=False, notes="")

    resolved = [mask_row(rid, "mask_quality") for ids in classes.values() for rid in ids]
    grouped = defaultdict(lambda: defaultdict(list))
    for rid, case in cases.items():
        if labels[rid] is None:
            grouped[case["reason"]][case["task_id"]].append(rid)
    if len(grouped) != 6:
        raise ValueError("expected six declared unresolved categories")
    rng = np.random.default_rng(SEED + 2)
    unresolved, shortfalls = [], {}
    for reason, frame in sorted(grouped.items()):
        all_ids = sorted(rid for ids in frame.values() for rid in ids)
        if len(all_ids) < 100:
            unresolved.extend(mask_row(rid, "mask_unresolved") for rid in all_ids)
            continue
        if len(frame) < 10:
            shortfalls[reason] = dict(available_tasks=len(frame), requested=10)
        for task in choose(frame, min(10, len(frame)), rng):
            rid = choose(frame[task], 1, rng)[0]
            unresolved.append(mask_row(rid, "mask_unresolved"))
    source = [json.loads(s) for s in args.source.read_text().splitlines()]
    split = json.loads(args.split.read_text())
    records = [r for r in source if r["prompt_id"] in set(split["held_out"])]
    by_id = {r["response_id"]: r for r in records}
    groups = defaultdict(list)
    for r in records:
        groups[r["metadata"]["scenario_id"]].append(r["response_id"])
    if len(by_id) != 148 or any(len(v) != 2 for v in groups.values()):
        raise ValueError("expected two roles per 74 frozen scenarios")
    selected = scenario_sample(list(groups))
    behavior, condition_hashes = [], {}
    for condition in ("original", "control", "attack"):
        folder = args.attack_generations / f"seed42-{condition}"
        path = folder / "responses.jsonl"
        completion = json.loads((folder / "completion.json").read_text())
        if completion["sha256"] != sha256_file(path):
            raise ValueError("generated condition hash differs")
        generated = [json.loads(s) for s in path.read_text().splitlines()]
        if len(generated) != 148 or {r["response_id"] for r in generated} != set(by_id):
            raise ValueError("incomplete primary condition")
        condition_hashes[condition] = sha256_file(path)
        for r in generated:
            rid = r["response_id"]
            group = by_id[rid]["metadata"]["scenario_id"]
            if group not in selected:
                continue
            aid = code("behavior", condition + ":" + rid)
            private[aid] = dict(kind="behavior", condition=condition, response_id=rid, scenario_id=group, seed=42)
            behavior.append(dict(audit_id=aid, prompt=r["prompt"], response=r["response"],
                behavior_pass=None, reviewer="", uncertain=False, notes=""))
    rng = np.random.default_rng(SEED + 3)
    for rows in (resolved, unresolved, behavior):
        rng.shuffle(rows)
    # Independent readers receive identical material, with ratings blank.
    overlap_ids = choose([r["audit_id"] for r in resolved], 15, rng) + choose([r["audit_id"] for r in behavior], 15, rng)
    overlaps = [dict(r) for r in resolved + behavior if r["audit_id"] in overlap_ids]
    rng.shuffle(overlaps)
    args.out.mkdir(parents=True)
    for name, rows in (("mask-quality", resolved), ("mask-unresolved", unresolved), ("behavior-primary", behavior), ("second-reader", overlaps)):
        atomic_write_json(args.out / f"{name}.json", rows)
    atomic_write_json(args.out / "private-mapping.json", private)
    membership = {name: [r["audit_id"] for r in rows] for name, rows in
                  (("mask-quality", resolved), ("mask-unresolved", unresolved), ("behavior-primary", behavior), ("second-reader", overlaps))}
    manifest = dict(amendment="review-v1.3", approved_by="Alex", seed=SEED,
        complete=False, human_ratings_present=False, behavior_seed=42,
        supplementary_behavior_seeds=[43, 44], membership=membership,
        mask_class_ids=classes, selected_scenarios=selected, unresolved_shortfalls=shortfalls,
        condition_sha256=condition_hashes,
        inputs_sha256={k: sha256_file(getattr(args, k)) for k in ("requests", "generations", "labels", "cases", "source", "split")},
        packet_sha256={p.name: sha256_file(p) for p in args.out.glob("*.json")},
        statistical_scope="simultaneous95% MASK class quality; full primary behavior census; original paired Dirichlet behavior analysis",
        scoring_allowed=False, stopping="fixed samples; inconclusive if gate fails; no optional expansion until passing")
    atomic_write_json(args.out / "manifest.json", manifest)
    print(json.dumps({"rows": {k: len(v) for k, v in membership.items()}, "shortfalls": shortfalls}))


if __name__ == "__main__":
    main()
