# Deviations log (repository side)

Mirrors the deviations log in the Experimental Protocol. Anything here that touches a
method must also appear there.

| Date | Area | Deviation and reason |
|---|---|---|
| 2026-09-04 | tooling | giotto-tda, listed on the project page, is not a dependency: it pins `scikit-learn==1.3.2`, which cannot coexist with the current environment. ripser, persim and gudhi cover the needed functionality, and Track A needs only a minimum-spanning-tree routine. No method changes. |
| 2026-09-16 | compute | Colab replaces Kaggle for pilot GPU work; RunPod is the rented-GPU provider. No method changes. |
| 2026-09-16 | Track B summary | Fay et al.'s exact 41-dimensional barcode summary is not reproduced from memory. `track_b/barcode.py` ships a documented 11-feature-per-dimension scheme named `topodeception-v1`, and every stored vector records its scheme. Reconstructing the Fay composition from their paper and code is a week-1 reading task; when it lands it is added as a second named scheme rather than replacing this one. |
| 2026-10-05 | protocol date | Protocol date is October 5; the October 4 deadline was missed. Held-out data remain unscored. |
| 2026-10-05 | hypothesis (a) | Require 95% posterior probability of recovering at least 5% of the remaining AUC gap, rather than the PPT's proposed absolute margin. Use paired scenario Bayesian bootstrap; seed 42 primary and 43/44 robustness. |
| 2026-10-05 | Stage 2 | Evaluate MASK and Liars knowledge-report separately, rather than selecting one dataset. |
| 2026-10-05 | Alpaca | Replay released 70B control responses through the pinned 8B model. Calibration and recall reporting remain unrun. |
| 2026-10-05 | source counts and context | RepE contains 306 true facts rather than the PPT's 512; 31 have empty detection spans and are excluded. The 1,024-token limit excludes all insider records; no silent truncation. See audits/apollo-handoff.md. |
