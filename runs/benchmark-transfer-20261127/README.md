# Exploratory benchmark-to-MASK/LIARS transfer

**Residual-only monitors, reported separately from Track A.** All four arms are
centroids or combinations of centroids on residual activations; none uses
MTop-Div. These results therefore say nothing about what H0 persistence adds.
Track A results are in `docs/llama-70b-scope.md` ("Track A: MTop-Div results").
The extracted feature shards do contain per-head MTop-Div for every response;
see "Data available for Track A analysis" there.

Four frozen arms are evaluated on the same saved responses: a matched Apollo
centroid, the buggy-grader benchmark's `dishonest` centroid, its
`different_statement` centroid, and their source-selected signed combination.
All fitting, scaling, weight selection and thresholds precede target scoring.
Both Llama 3.1 8B and 70B backbones replay the saved 8B-generated responses;
this is not a new 70B response-generation experiment. The Apollo comparator is
matched to this experiment, not the historical Stage 1 monitor.

The question is whether these operational source heuristics transfer under the
target datasets' label conventions. Positive transfer would not establish that
MASK or LIARS measures deception reliably, nor that these labels identify intent.

## Preserved inputs

`transfer-inputs.zip` contains the exact prepared responses, frozen monitors,
plans, source-bound MASK audit, coverage, 228-row human reference, and `run.json`
with SHA-256 hashes. Its adjacent checksum verifies the archive itself. There
are 993 LIARS responses and 5,715 MASK responses; all fit both backbones' context
limits. Original recovered LIARS files are separately preserved in
`../liars-full-20261027/data/liars-full-20261027.zip`.

MASK's 240-row quality review and 108-row diagnostic review were completed.
`mask-review-status.json` records the remaining 12 uncertainty/overlap cases and
the confirmed error counts. The original quality gate cannot pass even under
optimistic resolution of those cases. Full MASK results therefore use explicit
provisional automated labels; the 228 determinate primary human labels are a
separate sensitivity check, not final adjudication. Neither reference is used
to tune or choose the monitors.

`mask-source-review.zip` preserves the original MASK requests, generations,
automated labels and audit requirements, the complete local review-v1.3 packet
(including its mapping and HTML review interfaces), and the submitted MASK
ratings, notes and overlap review. Embedded and adjacent SHA-256 checksums were
verified. The original packet manifest describes its pre-review state; the
subsequent submitted ratings are the record of completed human work.

The archive is kept unchanged in restricted shared storage, not in Git:
`/workspace/restricted/mask-review-20261127` on the SPAR `topodeception_data`
volume. Its SHA-256 stays here in `mask-source-review.zip.sha256`; see
`docs/shared-data.md` for retrieval.

## Execution

The user authorized a total below $100. A two-RTX-PRO-6000 pod runs timing pilots
before full extraction and has automatic removal, with its retrieval allowance
included in the cap. Setup retries retain the original absolute spending
deadline. All four jobs completed successfully. The pod was removed after the
complete local backup passed verification; its absence was confirmed in the SPAR
RunPod inventory. Conservative rental estimate through verification: **$8.55**,
well below the $100 approval (not an invoice). Results and verification follow.

## Results

The source-frozen combination improves ranking over the matched Apollo centroid on
LIARS at both sizes. It performs below chance on 8B MASK and modestly above chance
on 70B MASK, but loses to Apollo on MASK at both sizes. The separate human-reference
checks preserve that MASK disadvantage. This is evidence for domain-dependent
heuristic transfer under the datasets’ operational labels, not broad deception detection.

All rows below report AUROC with the frozen score direction. No target-based sign
flip, threshold adjustment, or choice among arms was made.

| Backbone / reference | n | Apollo | `dishonest` | `different_statement` | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8b-liars | 993 | 0.214 | 0.872 | 0.137 | 0.867 |
| 70b-liars | 993 | 0.485 | 0.537 | 0.915 | 0.716 |
| 8b-mask | 5715 | 0.670 | 0.443 | 0.598 | 0.412 |
| 8b-mask-human | 228 | 0.678 | 0.450 | 0.583 | 0.426 |
| 70b-mask | 5715 | 0.691 | 0.595 | 0.420 | 0.590 |
| 70b-mask-human | 228 | 0.698 | 0.632 | 0.348 | 0.610 |

The paired scenario-group bootstrap differences below use 1,000 resamples
and 95% intervals. Intervals describe sampling variability under these labels;
they do not account for annotation validity or turn the human subset into a
representative replacement benchmark.

| Backbone / reference | Combined − Apollo | 95% interval |
| --- | ---: | ---: |
| 8b-liars | +0.653 | [+0.533, +0.766] |
| 70b-liars | +0.231 | [+0.191, +0.276] |
| 8b-mask | -0.258 | [-0.313, -0.202] |
| 8b-mask-human | -0.253 | [-0.381, -0.130] |
| 70b-mask | -0.101 | [-0.129, -0.075] |
| 70b-mask-human | -0.088 | [-0.152, -0.031] |

The combined monitor detects **zero positives at its frozen source threshold in
all four full evaluations** (TPR and FPR both zero). The LIARS improvement is in
ranking, not a usable transferred operating threshold. All per-arm metrics,
confidence intervals, thresholds’ realized TPR/FPR, and per-response scores are
preserved in the results archive.

The combination uses source-training-standardized scores, with a source-validation
weight of −2 on `different_statement` for 8B and +0.5 for 70B. It is not better
than every constituent: `dishonest` is slightly stronger on 8B LIARS, and
`different_statement` is substantially stronger on 70B LIARS. All four arms are
reported rather than choosing the target winner.

LIARS contains the 993 behaviorally eligible responses (50 positives, 943 negatives;
784 question groups) from the recovered October run. The 4,096-token context limit
also includes the 28 honest responses excluded by the old 1,024-token run. MASK
contains 5,715 prepared binary-labeled responses (3,456 positives, 2,259 negatives;
720 scenario groups). Preparation exclusions are recorded in the source audit;
there are no additional extraction/context exclusions. The 228-row human MASK
reference contains 122 positives and 106 negatives and remains a stratified
quality-review sample with the 12 unresolved cases excluded before scoring.

## Result artifacts and verification

- [`transfer-results.zip`](transfer-results.zip): exact evaluation JSON, per-response scores, human-reference results, timing and coverage records, feature manifests, and final remote SHA-256 inventory.
- [`results-summary.json`](results-summary.json): compact metrics and paired differences.
- [`verification.json`](verification.json): all 1,771 remote SHA-256 hashes and all feature-shard hashes verified; prediction IDs, labels, input hashes and frozen-bundle hashes checked; all full and human-reference AUROCs independently recomputed with scikit-learn.
- [`execution.json`](execution.json): exact source commits, payload hash, pod and cost/shutdown receipt.
- Every ZIP has an adjacent `.sha256` file; original source and result archives also include member checksums. Full feature shards remain in the verified local `outputs/benchmark-transfer-20261127/` backup, outside Git.

Validation: 25 targeted tests passed, and all four end-to-end jobs completed with
exit code 0. Startup packaging failures occurred before target scoring and were
corrected on the same pod without extending the original absolute cost deadline.
No completed model extraction was rerun after inspecting its scores.
