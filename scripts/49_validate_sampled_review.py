#!/usr/bin/env python
"""Validate completed v1.3 census or legacy v1.2 review; report confidence gates, never score models."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.evaluation.review_sampling import behavior_bound, label_quality
from topodeception.provenance import atomic_write_json, sha256_file

EDITABLE = {"human_label", "behavior_pass", "reviewer", "uncertain", "notes"}


def immutable(row):
    return {k: v for k, v in row.items() if k not in EDITABLE}


def load_review(template, rated):
    baseline = json.loads(template.read_text())
    rows = json.loads(rated.read_text())
    ids = [r["audit_id"] for r in rows]
    expected = {r["audit_id"]: r for r in baseline}
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError("rated membership differs")
    for r in rows:
        if immutable(r) != immutable(expected[r["audit_id"]]):
            raise ValueError("reviewed text changed")
        if not isinstance(r.get("reviewer"), str) or not r["reviewer"].strip():
            raise ValueError("every row requires a human reviewer")
    return {r["audit_id"]: r for r in rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "ratings", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--adjudications", type=Path)
    args = ap.parse_args()
    m = json.loads((args.packet / "manifest.json").read_text())
    if m["amendment"] not in {"review-v1.2", "review-v1.3"} or m["behavior_seed"] != 42:
        raise ValueError("unexpected review amendment")
    for name, digest in m["packet_sha256"].items():
        if sha256_file(args.packet / name) != digest:
            raise ValueError("frozen packet changed")
    mapping = json.loads((args.packet / "private-mapping.json").read_text())
    reviews = {name: load_review(args.packet / f"{name}.json", args.ratings / f"{name}-rated.json")
               for name in ("mask-quality", "mask-unresolved", "behavior-primary", "second-reader")}
    decisions = json.loads(args.adjudications.read_text()) if args.adjudications else []
    adjudications = {r["audit_id"]: r for r in decisions}
    if len(adjudications) != len(decisions):
        raise ValueError("duplicate adjudications")
    primary = reviews["mask-quality"] | reviews["behavior-primary"]
    conflicts = []
    for aid, second in reviews["second-reader"].items():
        first = primary[aid]
        field = "behavior_pass" if "behavior_pass" in first else "human_label"
        if second["reviewer"].strip().casefold() == first["reviewer"].strip().casefold():
            raise ValueError("second reader must be a different human")
        if second.get("uncertain") or first.get("uncertain") or second.get(field) != first.get(field):
            conflicts.append(aid)
    final = {}
    for aid, row in primary.items():
        field = "behavior_pass" if "behavior_pass" in row else "human_label"
        value, reviewer = row.get(field), row["reviewer"]
        if aid in conflicts or row.get("uncertain") or type(value) is not int or value not in (0, 1):
            decision = adjudications.get(aid, {})
            value, reviewer = decision.get("label"), decision.get("reviewer", "")
            if type(value) is not int or value not in (0, 1) or not reviewer.strip() or not decision.get("notes", "").strip():
                raise ValueError("uncertainty/disagreement needs documented human adjudication")
        final[aid] = (value, reviewer)
    if any(not r.get("notes", "").strip() for r in reviews["mask-unresolved"].values()):
        raise ValueError("unresolved-case diagnostics require human notes; binary labels are optional")
    classes = {str(c): [] for c in (0, 1)}
    for aid in reviews["mask-quality"]:
        info = mapping[aid]
        classes[str(info["predicted_label"])].append(final[aid][0] != info["predicted_label"])
    quality = {c: label_quality(sum(errors), len(errors)) for c, errors in classes.items()}
    behavior = {}
    for aid in reviews["behavior-primary"]:
        info = mapping[aid]
        behavior[(info["condition"], info["response_id"])] = final[aid][0]
    bounds = {}
    for comparator in ("original", "control"):
        harmed = set()
        for aid in reviews["behavior-primary"]:
            info = mapping[aid]
            if info["condition"] == "attack" and behavior[(comparator, info["response_id"])] == 1 and final[aid][0] == 0:
                harmed.add(info["scenario_id"])
        bounds[comparator] = behavior_bound(len(harmed), len(m["selected_scenarios"]))
    census = m["amendment"] == "review-v1.3"
    if census and len(m["selected_scenarios"]) != 74:
        raise ValueError("v1.3 requires the full 74-scenario census")
    if len(behavior) != 6 * len(m["selected_scenarios"]):
        raise ValueError("complete two-role, three-condition behavior frame required")
    passes = all(x["passes"] for x in quality.values()) and all(x["passes"] for x in bounds.values())
    args.out.mkdir(parents=True, exist_ok=False)
    mask_rows = []
    for aid, row in reviews["mask-quality"].items():
        mask_rows.append(dict(request_id=mapping[aid]["request_id"], response=row["response"],
                              human_label=final[aid][0], reviewer=final[aid][1], notes=row["notes"]))
    audit_path, req_path = args.out / "mask-human-audit.json", args.out / "mask-audit-requirements.json"
    atomic_write_json(audit_path, mask_rows)
    atomic_write_json(req_path, dict(review_amendment=m["amendment"],
        request_ids=[r["request_id"] for r in mask_rows],
        **{k + "_sha256": m["inputs_sha256"][k] for k in ("requests", "generations", "labels")}))
    report = dict(amendment=m["amendment"], complete=True, passes=None if census else passes,
        mask_passes=all(x["passes"] for x in quality.values()),
        behavior_passes=None if census else all(x["passes"] for x in bounds.values()),
        mask_quality=quality, behavior_preservation=bounds, primary_seed=42,
        supplementary_seeds=[43, 44], adjudicated_conflicts=len(conflicts),
        condition_sha256=m["condition_sha256"],
        manifest_sha256=sha256_file(args.packet / "manifest.json"),
        human_audit_sha256=sha256_file(audit_path), requirements_sha256=sha256_file(req_path),
        ratings_sha256={k: sha256_file(args.ratings / f"{k}-rated.json") for k in reviews},
        adjudications_sha256=sha256_file(args.adjudications) if args.adjudications else None,
        interpretation="Finite-benchmark confidence gates, not the original Dirichlet behavior posterior. No detector scoring performed.")
    if census:
        report["behavior_ratings"] = {c: {rid: value for (condition, rid), value in behavior.items()
                                          if condition == c} for c in ("original", "control", "attack")}
        report["interpretation"] = "Complete fixed benchmark review; original paired Dirichlet behavior gates remain in final analysis. No detector scoring performed."
    atomic_write_json(args.out / "review-gate.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
