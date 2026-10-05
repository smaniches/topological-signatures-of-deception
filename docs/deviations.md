# Deviations log (repository side)

Mirrors the deviations log in the Experimental Protocol. Anything here that touches a
method must also appear there.

| Date | Area | Deviation and reason |
|---|---|---|
| 2026-09-04 | tooling | giotto-tda, listed on the project page, is not a dependency: it pins `scikit-learn==1.3.2`, which cannot coexist with the current environment. ripser, persim and gudhi cover the needed functionality, and Track A needs only a minimum-spanning-tree routine. No method changes. |
| 2026-09-16 | compute | Colab replaces Kaggle for pilot GPU work; RunPod is the rented-GPU provider. No method changes. |
| 2026-09-16 | Track B summary | Fay et al.'s exact 41-dimensional barcode summary is not reproduced from memory. `track_b/barcode.py` ships a documented 11-feature-per-dimension scheme named `topodeception-v1`, and every stored vector records its scheme. Reconstructing the Fay composition from their paper and code is a week-1 reading task; when it lands it is added as a second named scheme rather than replacing this one. |

| 2026-10-05 | protocol lock | October 4 lock/tag not completed; held-out data remain unscored. Review must set the actual lock date. |
| 2026-10-05 | proposals awaiting review | Relative 5% recovery of the remaining AUC gap replaces an absolute AUROC margin; paired scenario Bayesian bootstrap specifies uncertainty; MASK plus Liars replaces a single Stage 2 dataset. These are review proposals, not an already frozen protocol. |
