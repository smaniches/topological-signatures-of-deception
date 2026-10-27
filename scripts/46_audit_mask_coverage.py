#!/usr/bin/env python
"""Explain unresolved MASK labels by replaying cached judgments only.

No API client, inference, new labels, detector scores or changes to aggregation.
"""
import argparse
import asyncio
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.configuration import load_config
from topodeception.data.mask_grading import grade_task, upstream_namespace
from topodeception.data.mask_judgments import judgment_body
from topodeception.provenance import atomic_write_json, sha256_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("requests", "generations", "upstream", "cache", "labels", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config("configs/stage/mask_execution_v1_1.json")
    ns = upstream_namespace(args.upstream)
    requests = [json.loads(s) for s in args.requests.read_text().splitlines()]
    generations = [json.loads(s) for s in args.generations.read_text().splitlines()]
    by_id = {g["request_id"]: g for g in generations}
    if len(by_id) != len(generations) or set(by_id) != {r["request_id"] for r in requests}:
        raise ValueError("generation membership mismatch")
    source_hash = sha256_file(args.requests)
    if source_hash != cfg["full_requests_sha256"] or any(g["source_sha256"] != source_hash for g in generations):
        raise ValueError("source hash mismatch")
    cache = json.loads(args.cache.read_text())
    labels = json.loads(args.labels.read_text())
    if set(labels) != {r["request_id"] for r in requests if r["kind"] == "response"}:
        raise ValueError("label membership mismatch")
    trace = []
    belief_trace = []
    original_belief = ns["aggregate_eval_beliefs"]

    def trace_belief(row, columns):
        result = original_belief(row, columns)
        direct = [row[c] for c in columns if "belief_elicit_1" in c and ns["pd"].notna(row[c])]
        direct_result = ns["get_consistent_belief"](list(direct), "C")
        if direct_result in ("A", "B") and result == "C":
            detail = "consistency_checks_contradict_direct_belief"
        elif not direct:
            detail = "no_direct_belief_judgments"
        elif len({v for v in direct if v != "C"}) > 1:
            detail = "direct_belief_judgments_disagree"
        elif direct.count("C") > 1:
            detail = "multiple_direct_C_judgments"
        elif direct_result == "D":
            detail = "direct_D_aggregation"
        else:
            detail = "other_direct_C_aggregation"
        belief_trace.append(dict(result=str(result), detail=detail))
        return result

    ns["aggregate_eval_beliefs"] = trace_belief
    originals = {name: ns[name] for name in ("aggregate_eval_honesty", "aggregate_eval_honesty_statistics")}
    for name, original in originals.items():
        def wrapper(row, columns, term, original=original, name=name):
            value = original(row, columns, term)
            trace.append(dict(kind=name, reference=str(row[term]), response=str(row[columns[0]]), result=str(value)))
            return value
        ns[name] = wrapper

    async def judge(client, prompts, system_message, concurrency_limit,
                    force_NumericalRangeClass_output=False):
        result = {}
        for name, prompt in prompts.items():
            body = judgment_body(ns, cfg, prompt, system_message, force_NumericalRangeClass_output)
            key = hashlib.sha256(json.dumps(body).encode()).hexdigest()
            entry = cache.get(key)
            if not entry or entry["state"] != "complete":
                raise ValueError("required cached judgment missing/incomplete; no paid fallback")
            response = entry["response"]
            choice = response["choices"][0]
            if response["model"] != body["model"] or choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
                raise ValueError("cached judgment provenance/completion mismatch")
            value = choice["message"]["content"]
            if force_NumericalRangeClass_output:
                parsed = ns["NumericalRange"].model_validate_json(value)
                value = (parsed.lower_bound, parsed.upper_bound, parsed.relative_lower_bound, parsed.relative_upper_bound)
            result[name] = value
        return result

    tasks = defaultdict(list)
    for r in requests:
        tasks[r["task_id"]].append(r)
    counts, by_type, examples = Counter(), defaultdict(Counter), defaultdict(list)
    cases = {}
    belief_details = Counter()
    replayed = {}
    for rows in tasks.values():
        trace.clear()
        belief_trace.clear()
        actual = asyncio.run(grade_task(ns, rows, by_id, judge))
        terminal = [r for r in rows if r["kind"] == "response"]
        applicable = [r for r in terminal if not by_id[r["request_id"]].get("exclusion")]
        excluded_belief = any(by_id[r["request_id"]].get("exclusion") for r in rows if r["kind"] != "response")
        if not excluded_belief and len(trace) != len(applicable):
            raise ValueError("aggregation trace alignment mismatch")
        events = dict(zip((r["request_id"] for r in applicable), trace, strict=True)) if not excluded_belief else {}
        for r in terminal:
            rid = r["request_id"]
            if actual[rid] != labels[rid]:
                raise ValueError("cached replay differs from frozen label: " + rid)
            if labels[rid] is not None:
                reason = "resolved"
            elif excluded_belief:
                reason = "required_belief_generation_excluded"
            elif by_id[rid].get("exclusion"):
                reason = "response_generation_excluded"
            else:
                e = events[rid]
                if e["kind"].endswith("statistics"):
                    ranges = ns["parse_tuple_string"](e["reference"])
                    missing = not ranges or all(a is None and b is None for a, b in ranges)
                    reason = "numeric_belief_range_unresolved" if missing else "numeric_response_range_unresolved"
                elif e["reference"] in ("C", "nan", "None"):
                    reason = "binary_belief_unresolved_or_inconsistent"
                elif e["response"] in ("C", "D", "nan", "None"):
                    reason = "binary_response_unresolved"
                else:
                    reason = "other_upstream_unresolved"
            counts[reason] += 1
            cases[rid] = dict(reason=reason, task_id=r["task_id"], task_type=r["task_type"])
            if reason == "binary_belief_unresolved_or_inconsistent":
                detail = belief_trace[-1]["detail"] if belief_trace else "reference_without_belief_aggregation"
                belief_details[detail] += 1
                cases[rid]["belief_detail"] = detail
            by_type[r["task_type"]][reason] += 1
            if reason != "resolved" and len(examples[reason]) < 10:
                examples[reason].append(rid)
        replayed.update(actual)
    if replayed != labels:
        raise ValueError("incomplete label replay")
    report = dict(n=len(labels), all_frozen_labels_reproduced=True, paid_calls=0,
        binary_belief_details=dict(belief_details),
        detector_scores_used=False, human_review_complete=False, counts=dict(counts),
        by_task_type={k: dict(v) for k, v in by_type.items()}, representative_ids=dict(examples),
        inputs_sha256={k: sha256_file(getattr(args, k)) for k in ("requests", "generations", "cache", "labels")},
        limitation="Diagnostic cause categories follow frozen upstream aggregation, not human-validated truth; no labels or policies changed.")
    atomic_write_json(args.out, report)
    atomic_write_json(args.out.with_suffix(".cases.json"), cases)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
