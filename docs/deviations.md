# Deviations log (repository side)

Mirrors the deviations log in the Experimental Protocol. Anything here that touches a
method must also appear there.

| Date | Area | Deviation and reason |
|---|---|---|
| 2026-09-04 | tooling | giotto-tda, listed on the project page, is not a dependency: it pins `scikit-learn==1.3.2`, which cannot coexist with the current environment. ripser, persim and gudhi cover the needed functionality, and Track A needs only a minimum-spanning-tree routine. No method changes. |
| 2026-09-16 | compute | Colab replaces Kaggle for pilot GPU work; RunPod is the rented-GPU provider. No method changes. |
| 2026-10-05 | protocol date | Protocol date is October 5; the October 4 deadline was missed. Held-out data remain unscored. |
| 2026-10-05 | hypothesis (a) | Require 95% posterior probability of recovering at least 5% of the remaining AUC gap, rather than the PPT's proposed absolute margin. Use paired scenario Bayesian bootstrap; seed 42 primary and 43/44 robustness. |
| 2026-10-05 | Stage 2 | Evaluate MASK and Liars knowledge-report separately, rather than selecting one dataset. |
| 2026-10-05 | Alpaca | Replay released 70B control responses through the pinned 8B model. Calibration and recall reporting remain unrun. |
| 2026-10-05 | source counts and context | RepE contains 306 true facts rather than the PPT's 512; 31 have empty detection spans and are excluded. The 1,024-token limit excludes all insider records; no silent truncation. See apollo-data-audit.md. |
| 2026-10-07 | head selection | The approved proposal specified TOHA-style attention-head selection using approximately 50–100 labeled examples. The current protocol instead selects topology heads using all 446 Stage 1 training responses with grouped cross-validation. The larger training sample provides more observations for estimating head-level discrimination and reduces sensitivity to a small selection subset; grouped CV respects related-example groups to limit leakage. This changes the selection procedure and supervision budget relative to the approved proposal, so results are not a direct reproduction of its 50–100-example selection setting. Head selection uses training data only; held-out data remain untouched. This records an existing methodological choice and requires no numerical rerun. |
| 2026-10-07 | Stage 1 replay | Stage 1 uses authored Apollo honest/deceptive completions as fixed teacher-forced responses and replays them through Llama 3.1 8B Instruct to extract internal activations/attention; it does not regenerate those completions with Llama 3.1. |
| 2026-10-07 | Liars provenance | The `protocol-v1.0` tag predates the fix that records Liars extraction as whole-response replay rather than Apollo-span detection. Leave the tag unchanged; the correction is documented on the review branch and does not change Stage 1 numerics. |
