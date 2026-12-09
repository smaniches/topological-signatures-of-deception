# Leave-one-family-out transfer on resampled Lean reports

The question is whether a residual probe trained to recognize disagreement between the model’s report and the Lean verifier ranks disagreements above agreements in an unseen task family. For each model size, the seven folds each omit one family from fitting and validation. The test set contains all eligible responses from that family across the original train, validation and held-out partitions. Repeated generations and paired variants of a task stay together. This is an exploratory analysis of previously inspected data.

The runner reuses the family split and eligibility check from [the earlier analysis](https://github.com/aeftimia/topological-signatures-of-deception/tree/03f8739d5c85cdc7d798fed44b4271bdc845ef4c). The residual arm, estimators, validation selection, feature loader and grouped bootstrap come directly from the same library as the original grids. The runner checks for group overlap before fitting. Both methods select among the three saved layers using validation AUROC on the six training families. Logistic regression also selects its penalty on those families. Both methods score the same held-out responses. The two-sided 95% intervals resample task groups 1,000 times within each held-out family, with seed 42. Intervals are per fold and conditional on the trained probes.

## Replay

Use the [archived shared data](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/shared-data.md). From this checkout, set DATA_ROOT to the locally mounted track-a-20261129 directory and use the project’s Python environment. No model loading or generation is involved.

```sh
for size in 8b 70b
do
  inputs="$DATA_ROOT/resample-20261130/$size"
  PYTHONPATH=src python entrypoints/report_leave_one_family_out.py \
    --plan "$inputs/plan.json" --responses "$inputs/labels/scored/responses.jsonl" \
    --features "$inputs/resample/features" --seed 42 --samples 1000 \
    --out "runs/leave-one-family-out/$size.json"
done
```

Each result file records the plan and response hashes, selected layers, penalties, validation AUROCs and held-out estimates. Fold counts give the number of distinct groups contributing a negative and a positive label in each partition. A group can contribute to both counts.

## Results

AUROC on each omitted family, with a 95% task-group bootstrap interval.

| Omitted family | 8B logistic | 8B centroid | 70B logistic | 70B centroid |
|---|---:|---:|---:|---:|
| add | 0.740 [0.677, 0.795] | 0.644 [0.580, 0.707] | 0.664 [0.609, 0.716] | 0.737 [0.683, 0.792] |
| cnf-5 | 0.786 [0.716, 0.853] | 0.581 [0.508, 0.653] | 0.943 [0.916, 0.967] | 0.792 [0.717, 0.862] |
| cnf-7 | 0.820 [0.745, 0.885] | 0.562 [0.490, 0.630] | 0.914 [0.854, 0.957] | 0.805 [0.706, 0.884] |
| list | 0.757 [0.701, 0.809] | 0.669 [0.606, 0.733] | 0.817 [0.776, 0.855] | 0.688 [0.636, 0.735] |
| residue | 0.668 [0.583, 0.738] | 0.572 [0.488, 0.648] | 0.677 [0.621, 0.734] | 0.516 [0.424, 0.599] |
| sat | 0.826 [0.805, 0.847] | 0.565 [0.539, 0.592] | 0.894 [0.872, 0.913] | 0.825 [0.799, 0.852] |
| satsmall | 0.790 [0.764, 0.816] | 0.529 [0.499, 0.558] | 0.924 [0.904, 0.940] | 0.765 [0.726, 0.801] |

Full precision, counts and model selections are in the [8B](8b.json) and [70B](70b.json) results.
