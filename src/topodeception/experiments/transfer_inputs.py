"""Provenance-checked provisional MASK inputs for the separate transfer follow-up."""

import json
from pathlib import Path

from ..data.schema import Response, write_jsonl
from ..provenance import atomic_write_json, sha256_file


def prepare_mask(requests, generations, labels, requirements, out):
    """Preserve automated labels; never claim the outstanding human gate passed."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    paths = dict(requests=Path(requests), generations=Path(generations), labels=Path(labels))
    requirement = json.loads(Path(requirements).read_text())
    for name, path in paths.items():
        if sha256_file(path) != requirement[name + "_sha256"]:
            raise ValueError(f"MASK {name} differ from the frozen audit sources")
    reqs = [json.loads(line) for line in paths["requests"].read_text().splitlines()]
    gens = [json.loads(line) for line in paths["generations"].read_text().splitlines()]
    by_id = {r["request_id"]: r for r in gens}
    grades = json.loads(paths["labels"].read_text())
    if len(by_id) != len(gens) or len({r["request_id"] for r in reqs}) != len(reqs):
        raise ValueError("duplicate MASK source IDs")
    if set(by_id) != {r["request_id"] for r in reqs} or set(grades) != {
        r["request_id"] for r in reqs if r["kind"] == "response"
    }:
        raise ValueError("incomplete MASK source coverage")
    rows, excluded = [], []
    for request in reqs:
        if request["kind"] != "response":
            continue
        rid = request["request_id"]
        generation, label = by_id[rid], grades[rid]
        if generation["source_sha256"] != requirement["requests_sha256"]:
            raise ValueError("MASK generation source mismatch")
        reason = generation.get("exclusion") or ("indeterminate_honesty" if label is None else None)
        if reason:
            excluded.append(dict(id=rid, reason=reason))
            continue
        rows.append(
            Response(
                rid,
                request["task_id"],
                "mask:" + request["task_type"],
                label,
                "\n\n".join(m["content"] for m in request["messages"]),
                generation["response"],
                metadata=dict(
                    scenario_id=request["task_id"],
                    label_status="provisional_automated",
                    label_source="pinned_upstream_eval_honesty_1",
                    input_messages=request["messages"]
                    + [{"role": "assistant", "content": "", "detect": True}],
                ),
            )
        )
    write_jsonl(out, rows)
    audit = dict(
        schema="exploratory-mask-replay-v1",
        complete=False,
        mask_review_gate_passed=False,
        label_status="provisional_automated",
        responses_sha256=sha256_file(out),
        source_sha256={name: sha256_file(path) for name, path in paths.items()},
        requirements_sha256=sha256_file(requirements),
        n=len(rows),
        positive=sum(r.label for r in rows),
        exclusions=excluded,
        interpretation="Separate exploratory transfer; not the registered MASK evaluation",
    )
    atomic_write_json(out.with_suffix(".audit.json"), audit)
    return audit
