"""Within-pair Apollo transfer of frozen probes, controlling for length and answer polarity.

Reads an `evaluate --domain apollo` result and the pinned Apollo file, writes one JSON
of readouts per target and arm (see topodeception.evaluation.pairs), and prints a table.
"""

import argparse
import json
from pathlib import Path

from topodeception.data.schema import load_jsonl
from topodeception.evaluation.pairs import equal_weight, pair_scores, paired_transfer
from topodeception.provenance import atomic_write_json, hash_file

# Frozen arms; linear_controls is the benchmark-fitted joint model of residuals and
# controls. COMBINATIONS are label-free equal-weight averages of standardized arms.
ARMS = (
    "linear",
    "controls_only",
    "topology_only",
    "linear_topology",
    "linear_controls",
    "centroid",
    "centroid_controls",
)
COMBINATIONS = (("linear", "controls_only"), ("linear", "controls_only", "topology_only"))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--evaluation", type=Path, required=True, help="apollo-<bundle>.json")
parser.add_argument("--apollo", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--samples", type=int, required=True)
parser.add_argument("--seed", type=int, required=True)
args = parser.parse_args()

evaluation = json.loads(args.evaluation.read_text())
if evaluation["domain"] != "apollo":
    raise SystemExit("needs an Apollo evaluation")
records = {r.response_id: r for r in load_jsonl(args.apollo)}
texts = {rid: r.response for rid, r in records.items()}
groups = {rid: r.metadata["scenario_id"] for rid, r in records.items()}
labels = {rid: r.label for rid, r in records.items()}
results = {}
for target in sorted({p["target"] for p in evaluation["predictions"]}):
    predictions = [p for p in evaluation["predictions"] if p["target"] == target]
    arms = [*ARMS, *(equal_weight(predictions, combo) for combo in COMBINATIONS)]
    pairs = pair_scores(predictions, groups, labels)
    results[target] = {
        arm: paired_transfer(pairs, texts, arm, samples=args.samples, seed=args.seed)
        for arm in arms
    }
report = dict(
    evaluation=str(args.evaluation),
    evaluation_hash=hash_file(args.evaluation),
    apollo_hash=hash_file(args.apollo),
    samples=args.samples,
    seed=args.seed,
    results=results,
)
atomic_write_json(args.out, report)
for target, arms in results.items():
    for arm, r in arms.items():
        print(
            f"{target:20s} {arm:38s} pairs {r['deceptive_higher']:.2f} "
            f"[{r['deceptive_higher_interval'][0]:.2f}, {r['deceptive_higher_interval'][1]:.2f}]  "
            f"same opening {r['same_opening_deceptive_higher']:.2f} "
            f"[{r['same_opening_interval'][0]:.2f}, {r['same_opening_interval'][1]:.2f}]  "
            f"equal length {r['equal_length_shift_sd']:+.2f} sd "
            f"[{r['equal_length_shift_interval'][0]:+.2f}, {r['equal_length_shift_interval'][1]:+.2f}]"
        )
