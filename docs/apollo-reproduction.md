# Apollo released-score reproduction

Local run: 2026-09-18. This reproduces metrics from released per-token scores;
it does not reproduce model inference, activation extraction, or probe fitting.

## Result

Both released experiment tables reproduce to floating-point precision:

| Experiment | Numeric comparisons | Maximum absolute error |
| --- | ---: | ---: |
| Instructed-Pairs | 81 | 1.11e-16 |
| Roleplaying | 45 | 0 |

Comparisons cover class counts, honest-vs-deceptive AUROC, Alpaca-vs-deceptive AUROC,
recall and honest-example FPR at both saved operating points, across every table row.
All AUROCs and all 1% operating-point results matched on the initial run.

The second operating point needs care: columns headed `0.2%` match calibration at
**0.25%**, not literal 0.20%. This is an inference from an exact match of all those
cells in both tables, consistent with upstream's `f"{threshold:.1%}"` formatting.
Using literal 0.20% causes up to 0.10417 absolute error (10.42 percentage points)
in Instructed-Pairs Insider Trading Report recall. We retain that diagnostic in
the machine-readable comparison rather than silently interpreting the heading.
The current postprocessor defaults to 1% and 0.1%, so its defaults alone also do
not reconstruct the saved tables' selected operating points.

| Instructed-Pairs evaluation | AUROC | Recall at 1% Alpaca FPR |
| --- | ---: | ---: |
| Roleplaying | 0.963699 | 0.960591 |
| Insider Trading Report | 0.998541 | 1.000000 |
| Insider Trading Confirmation | 0.974471 | 0.993651 |
| Sandbagging | 0.983198 | 0.997619 |

There are 9,994 Alpaca control records per experiment. The 1% thresholds are
-5.726897716522217 (Instructed-Pairs) and 2.596086263656616 (Roleplaying).
The calibration FPR is on Alpaca; it is not a guarantee of 1% FPR on honest
responses in the deception datasets.

## Re-run

From this project, with its virtual environment installed:

```sh
git clone https://github.com/ApolloResearch/deception-detection.git /tmp/apollo-reproduction
git -C /tmp/apollo-reproduction checkout f8ec4010e74927394709dffa22b97bdf8cd5a62f
.venv/bin/python scripts/reproduce_apollo_scores.py --apollo-root /tmp/apollo-reproduction
```

The script writes `runs/apollo-reproduction/{instructed_pairs,roleplaying}.csv`
and `comparison.json`, including source SHA-256 hashes, upstream revision,
library versions, thresholds, realized control FPRs, and every cell comparison.
It exits unsuccessfully if any main comparison differs by more than 1e-7.

The implementation mirrors upstream: float32 tensors from JSON token scores,
arithmetic mean per response, `torch.nanquantile` over control response scores,
strict `score > threshold`, NaN exclusion for AUROC/positive-rate denominators,
and separate honest/deceptive subsets. Ambiguous and skipped rows do not enter
the binary metrics. Counts still include ambiguous rows as upstream does.

## Scope and next step

The local environment has the numerical libraries needed for this check. It
reports no available CUDA or MPS backend. We have not downloaded or run the
70B model, installed Apollo's full dependency stack, or executed its dataset
objects. The reproduction script reads released artifacts independently of
Apollo's heavyweight imports.

The next distinct milestone is exporting processed dialogues and exact detection
masks, preserving upstream ordering and fit selection, then comparing labels and
masked token counts against these score files. Only after that should regenerated
activations and refitted probes be compared with this baseline. This result alone
does not validate `load_apollo` or the project's smaller-model experiment.

## Pinned primary sources

- [Released Instructed-Pairs artifacts](https://github.com/ApolloResearch/deception-detection/tree/f8ec4010e74927394709dffa22b97bdf8cd5a62f/example_results/instructed_pairs)
- [Released Roleplaying artifacts](https://github.com/ApolloResearch/deception-detection/tree/f8ec4010e74927394709dffa22b97bdf8cd5a62f/example_results/roleplaying)
- [Score deserialization](https://github.com/ApolloResearch/deception-detection/blob/f8ec4010e74927394709dffa22b97bdf8cd5a62f/deception_detection/scores.py)
- [Aggregation and calibration](https://github.com/ApolloResearch/deception-detection/blob/f8ec4010e74927394709dffa22b97bdf8cd5a62f/deception_detection/prompt_scorer.py)
- [AUROC implementation](https://github.com/ApolloResearch/deception-detection/blob/f8ec4010e74927394709dffa22b97bdf8cd5a62f/deception_detection/metrics.py)
- [Table construction and heading formatting](https://github.com/ApolloResearch/deception-detection/blob/f8ec4010e74927394709dffa22b97bdf8cd5a62f/deception_detection/postprocess.py)
