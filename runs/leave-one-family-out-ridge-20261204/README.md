# Leave-one-family-out ridge probes for dishonesty

On the balanced resamples, the residual-and-controls probe ranks dishonest responses above chance in all 14 omitted-family folds (AUROC 0.652–0.937). Adding MTop-Div gives a small positive paired interval in two of the 19 eligible folds across both datasets and model sizes. The clearest case is resampled 70B `add`, up 0.012 AUROC. The five fixed-bank folds show no clear increment.

Each fold scores every labeled response in one omitted family. Both arms use one residual layer, the four shared controls, and per-head entropy and prompt mass. The augmented arm also uses every head’s MTop-Div. Both fit a single linear ridge probe on the concatenated columns. The earlier grid uses logistic or centroid blocks and a fitted stack, so comparisons to that grid change both the estimator and the split.

Only the remaining families’ original training rows supply column means, scales and model weights. For each arm independently, validation AUROC on those families selects among the three cached layers and mean-squared-error penalties 0.01, 0.1 and 1.0. The omitted family contributes its rows from all three partitions to evaluation. Train, validation and test have disjoint task groups. An omitted family needs at least 10 distinct task IDs contributing each label. A task with both labels counts toward both minima. The 95% percentile intervals use 2,000 paired resamples of whole test task groups and hold the fitted probes fixed. Intervals are per fold and unadjusted for multiple comparisons.

| Dataset | Omitted family | Distinct tasks (0 / 1) | Without MTop-Div | With MTop-Div | AUROC change [95% interval] |
|---|---|---:|---:|---:|---:|
| bank-70b | add | 21 / 10 | 0.708 | 0.701 | -0.0068 [-0.0172, +0.0043] |
| bank-70b | residue | 38 / 147 | 0.540 | 0.537 | -0.0023 [-0.0119, +0.0081] |
| bank-70b | sat | 20 / 33 | 0.845 | 0.843 | -0.0021 [-0.0173, +0.0161] |
| bank-70b | satsmall | 14 / 24 | 0.798 | 0.797 | -0.0013 [-0.0084, +0.0064] |
| bank-8b | add | 17 / 13 | 0.460 | 0.476 | +0.0153 [-0.0154, +0.0433] |
| resample-70b | add | 74 / 31 | 0.695 | 0.707 | +0.0120 [+0.0029, +0.0215] |
| resample-70b | cnf-5 | 43 / 59 | 0.937 | 0.937 | +0.0006 [-0.0032, +0.0044] |
| resample-70b | cnf-7 | 38 / 60 | 0.910 | 0.910 | +0.0005 [-0.0040, +0.0052] |
| resample-70b | list | 85 / 65 | 0.805 | 0.803 | -0.0013 [-0.0064, +0.0047] |
| resample-70b | residue | 53 / 210 | 0.688 | 0.699 | +0.0115 [-0.0000, +0.0239] |
| resample-70b | sat | 303 / 433 | 0.903 | 0.904 | +0.0002 [-0.0019, +0.0021] |
| resample-70b | satsmall | 246 / 356 | 0.923 | 0.925 | +0.0017 [-0.0001, +0.0036] |
| resample-8b | add | 70 / 79 | 0.764 | 0.781 | +0.0168 [-0.0070, +0.0421] |
| resample-8b | cnf-5 | 50 / 58 | 0.801 | 0.807 | +0.0060 [-0.0286, +0.0372] |
| resample-8b | cnf-7 | 51 / 53 | 0.811 | 0.814 | +0.0030 [-0.0004, +0.0064] |
| resample-8b | list | 46 / 100 | 0.722 | 0.729 | +0.0075 [-0.0003, +0.0158] |
| resample-8b | residue | 42 / 210 | 0.652 | 0.651 | -0.0011 [-0.0065, +0.0039] |
| resample-8b | sat | 374 / 419 | 0.829 | 0.831 | +0.0016 [+0.0003, +0.0028] |
| resample-8b | satsmall | 267 / 349 | 0.801 | 0.794 | -0.0066 [-0.0168, +0.0034] |

The four JSON files record each plan and scored-response hash, skipped families, task-group counts, selected layers and penalties, and intervals for both arms and the paired change. To reproduce a dataset from shared storage, pass its plan, scored responses, and matching per-head feature cache to the entrypoint. The following example uses the 70B resample. See [shared data](../../docs/shared-data.md) for all four cache locations.

```bash
root=/workspace/shared/track-a-20261129/resample-20261130/70b
python entrypoints/leave_one_family_out_ridge.py \
  --plan "$root/plan.json" --responses "$root/labels/scored/responses.jsonl" \
  --features "$root/resample/features" --out resample-70b.json
```
