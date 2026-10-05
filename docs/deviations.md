# Deviations log (repository side)

Mirrors the deviations log in the Experimental Protocol. Anything here that touches a
method must also appear there.

| Date | Area | Deviation and reason |
|---|---|---|
| 2026-09-04 | tooling | giotto-tda, listed on the project page, is not a dependency: it pins `scikit-learn==1.3.2`, which cannot coexist with the current environment. ripser, persim and gudhi cover the needed functionality, and Track A needs only a minimum-spanning-tree routine. No method changes. |
| 2026-09-16 | compute | Colab replaces Kaggle for pilot GPU work; RunPod is the rented-GPU provider. No method changes. |
| 2026-09-16 | Track B summary | Fay et al.'s exact 41-dimensional barcode summary is not reproduced from memory. `track_b/barcode.py` ships a documented 11-feature-per-dimension scheme named `topodeception-v1`, and every stored vector records its scheme. Reconstructing the Fay composition from their paper and code is a week-1 reading task; when it lands it is added as a second named scheme rather than replacing this one. |
| 2026-10-05 | protocol lock | Initial technical lock dated October 5 instead of October 4; held-out data remain unscored. No backdating. |
| 2026-10-05 | v1.0 methods | Relative 5% recovery of the remaining AUC gap replaces an absolute AUROC margin; paired scenario Bayesian bootstrap specifies uncertainty; MASK plus Liars replaces a single Stage 2 dataset. Seed 42 is primary; 43/44 are robustness checks. |
| 2026-10-05 | v1.0 scope | Lock covers the Stage 1 matched comparison and Stage 2 MASK/Liars evaluation plan. Stage 3 attack parameters and behavior-preservation criteria require a separate preregistration before attacks run. Alpaca-calibrated recall is deferred; this version reports AUROC. This is narrower than a complete three-stage preregistration. |
| 2026-10-05 | null scope | Required development topology null uses 1,000 within-scenario training-label swaps per seed, repeating standalone head selection. It does not test incremental augmentation gain. Residualization remains a development diagnostic. |
