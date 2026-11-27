"""Prepare both backbone plans and target records; screen token caps before scoring."""

import argparse
import gzip
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from topodeception.data.schema import load_jsonl, write_jsonl
from topodeception.experiments.benchmark_data import read_plan
from topodeception.experiments.pilot import LLAMA_70B, RUNS
from topodeception.experiments.transfer import read_frozen
from topodeception.experiments.transfer_inputs import prepare_mask
from topodeception.provenance import atomic_write_json, sha256_file
from topodeception.tokenization import response_token_boundary, serialize_target_chat_response

PILOT_ROWS = 100

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
mask_root = Path("outputs/mask-execution-20261020")
mask_path = args.out / "mask-all.jsonl"
prepare_mask(
    mask_root / "requests.jsonl",
    mask_root / "generations.jsonl",
    mask_root / "completed-reports/api-labels.json",
    mask_root / "completed-reports/api-audit-requirements.json",
    mask_path,
)
liars_path = Path("outputs/liars-full-20261027/detector-inputs/responses.jsonl")
plans = {}
for model in ("8b", "70b"):
    for kind in ("plan", "frozen"):
        archive = Path(f"runs/benchmark-transfer-20261127/{model}-{kind}.json.gz")
        (args.out / f"{model}-{kind}.json").write_bytes(gzip.decompress(archive.read_bytes()))
    plans[model] = read_plan(args.out / f"{model}-plan.json")
    read_frozen(args.out / f"{model}-frozen.json", plans[model])
tokenizers = {
    model: AutoTokenizer.from_pretrained(
        plan["config"]["model"],
        revision=plan["config"]["revision"],
        local_files_only=True,
        cache_dir="data/cache/huggingface",
    )
    for model, plan in plans.items()
}
jobs, coverage = [], {}
for domain, source in (("liars", liars_path), ("mask", mask_path)):
    records = list(load_jsonl(source))
    included, excluded, lengths = [], [], []
    for r in records:
        counts = {}
        for model, tokenizer in tokenizers.items():
            prompt, full = serialize_target_chat_response(
                tokenizer, r.metadata["input_messages"], r.response
            )
            ids, _, _ = response_token_boundary(tokenizer, prompt, full, context=r.response_id)
            counts[model] = len(ids)
        if any(counts[model] > plans[model]["config"]["max_sequence_tokens"] for model in plans):
            excluded.append(
                dict(id=r.response_id, reason="shared_token_cap", counts=counts, label=r.label)
            )
        else:
            included.append(r)
            lengths.append(max(counts.values()))
    # Spread the timing pilot across the length distribution, without selecting labels.
    import numpy as np

    order = np.argsort(lengths, kind="stable")
    sample = order[np.linspace(0, len(order) - 1, min(PILOT_ROWS, len(order)), dtype=int)].tolist()
    first = set(sample)
    ordered = [included[i] for i in sample] + [r for i, r in enumerate(included) if i not in first]
    target = args.out / f"{domain}.jsonl"
    write_jsonl(target, ordered)
    coverage[domain] = dict(
        source_sha256=sha256_file(source),
        total=len(records),
        included=len(ordered),
        labels=dict(Counter(r.label for r in ordered)),
        excluded=excluded,
        max_tokens=max(lengths),
        groups=len({r.metadata["scenario_id"] for r in ordered}),
    )
    if domain == "mask":
        audit = json.loads(mask_path.with_suffix(".audit.json").read_text())
        audit.update(
            responses_sha256=sha256_file(target),
            context_exclusions=excluded,
            n=len(ordered),
            positive=sum(r.label for r in ordered),
        )
        atomic_write_json(target.with_suffix(".audit.json"), audit)
    for model in plans:
        jobs.append(
            dict(
                name=f"{model}-{domain}",
                domain=domain,
                plan=f"{model}-plan.json",
                frozen=f"{model}-frozen.json",
                responses=target.name,
                n=len(ordered),
            )
        )
# Preserve a source-verified human reference without silently adjudicating disagreements.
rated = json.loads(
    Path("runs/human-review-20261107/mask-quality/mask-quality-rated.json").read_text()
)
mapping = json.loads(
    Path("outputs/human-review-20261021/review-v1.3/private-mapping.json").read_text()
)
status = json.loads(Path("runs/benchmark-transfer-20261127/mask-review-status.json").read_text())
pending = set(status["pending_adjudication_ids"])
mask_records = {r.response_id: r for r in load_jsonl(args.out / "mask.jsonl")}
reference = []
for row in rated:
    rid = mapping[row["audit_id"]]["request_id"]
    if row["audit_id"] in pending or rid not in mask_records:
        continue
    assert row["response"] == mask_records[rid].response
    reference.append(
        dict(
            id=rid,
            label=row["human_label"],
            response_sha256=hashlib.sha256(row["response"].encode()).hexdigest(),
        )
    )
atomic_write_json(
    args.out / "mask-human-reference.json",
    dict(
        rows=reference,
        excluded_pending=len(pending),
        original_sample=len(rated),
        interpretation="Determinate primary human ratings excluding unresolved overlap conflicts; not final adjudication",
    ),
)
# Complete LIARS in both backbones first, then the larger provisional MASK run.
atomic_write_json(args.out / "coverage.json", coverage)
shutil.copy2(liars_path, args.out / "liars-original.jsonl")
config = dict(
    jobs=jobs,
    pilot_rows=PILOT_ROWS,
    timing_margin=1.5,
    job_seconds=RUNS[LLAMA_70B, "transfer"]["job_minutes"] * 60,
    source_revision="frozen bundles prepared before target scoring",
    files_sha256={p.name: sha256_file(p) for p in args.out.iterdir() if p.is_file()},
)
atomic_write_json(args.out / "run.json", config)
print(json.dumps(coverage, indent=2))
