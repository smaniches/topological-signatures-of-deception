"""Read already-frozen scores against the separate determinate human MASK reference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from topodeception.experiments.transfer import ARMS, summarize_scores
from topodeception.provenance import atomic_write_json, sha256_file

parser = argparse.ArgumentParser(description=__doc__)
for name in ("evaluation", "reference", "frozen", "responses", "out"):
    parser.add_argument(f"--{name}", type=Path, required=True)
args = parser.parse_args()
if args.out.exists():
    raise FileExistsError(args.out)
evaluation = json.loads(args.evaluation.read_text())
reference = json.loads(args.reference.read_text())
frozen = json.loads(args.frozen.read_text())
if evaluation["bundle_hash"] != frozen["hash"] or evaluation["domain"] != "mask":
    raise ValueError("evaluation and human check bundle/domain differ")
responses = {r["response_id"]: r for r in map(json.loads, args.responses.read_text().splitlines())}
predictions = {r["id"]: r for r in evaluation["predictions"]}
labels, groups, selected = [], [], []
for row in reference["rows"]:
    rid = row["id"]
    assert hashlib.sha256(responses[rid]["response"].encode()).hexdigest() == row["response_sha256"]
    labels.append(row["label"])
    selected.append(predictions[rid])
    groups.append(predictions[rid]["group"])
scores = {arm: np.array([r["scores"][arm] for r in selected]) for arm in ARMS}
thresholds = {arm: m["threshold"] for arm, m in frozen["monitors"].items()}
thresholds["combined"] = frozen["combination"]["threshold"]
results, gaps = summarize_scores(np.array(labels), scores, groups, thresholds, frozen["config"])
atomic_write_json(
    args.out,
    dict(
        results=results,
        auroc_difference_from_apollo=gaps,
        interpretation=reference["interpretation"],
        reference_sha256=sha256_file(args.reference),
        evaluation_sha256=sha256_file(args.evaluation),
        bundle_hash=frozen["hash"],
        source_split_hash=frozen["source_split_hash"],
        no_refitting=True,
    ),
)
