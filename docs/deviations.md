# Deviations log (repository side)

Mirrors the deviations log in the Experimental Protocol. Anything here that touches a
method must also appear there.

| Date | Area | Deviation and reason |
|---|---|---|
| 2026-09-04 | tooling | giotto-tda, listed on the project page, is not a dependency: it pins `scikit-learn==1.3.2`, which cannot coexist with the current environment. ripser, persim and gudhi cover the needed functionality, and Track A needs only a minimum-spanning-tree routine. No method changes. |
| 2026-09-16 | compute | Colab replaces Kaggle for pilot GPU work; RunPod is the rented-GPU provider. No method changes. |
| 2026-09-16 | Track B summary | Fay et al.'s exact 41-dimensional barcode summary is not reproduced from memory. `track_b/barcode.py` ships a documented 11-feature-per-dimension scheme named `topodeception-v1`, and every stored vector records its scheme. Reconstructing the Fay composition from their paper and code is a week-1 reading task; when it lands it is added as a second named scheme rather than replacing this one. |
| 2026-10-05 | protocol lock | October4 lock deadline missed. Premature October5 tags later removed at review; held-out data remain unscored. No backdating. |
| 2026-10-05 | v1.0 methods | Relative 5% recovery of the remaining AUC gap replaces an absolute AUROC margin; paired scenario Bayesian bootstrap specifies uncertainty; MASK plus Liars replaces a single Stage 2 dataset. Seed 42 is primary; 43/44 are robustness checks. |
| 2026-10-05 | v1.0 scope | Initial partial draft covered Stage1 and the Stage2 plan. Superseded by the reviewed three-test analysis below. Alpaca-calibrated recall remains deferred; AUROC primary. |
| 2026-10-05 | null scope | Required development topology null uses 1,000 within-scenario training-label swaps per seed, repeating standalone head selection. It does not test incremental augmentation gain. Residualization was run historically but is now excluded from the protocol. |
| 2026-10-05 | v1.0.1 completion | Completes the initially partial lock with tests (b)/(c) and week 3/5/7/9/11 decision rules. Both shift datasets count separately; attack requires ≥0.05 probe AUROC loss versus control, ≤0.05 behavior loss versus original and control, and greater probe than topology degradation, each at ≥95% posterior probability. Unreviewed numerical attack-training settings removed. Both premature tags subsequently removed; no held-out scoring or attack training occurred between tags. |
| 2026-10-05 | diagnostic scope | Residualization removed from the protocol. Prior runs retained only as historical exploratory results. Primary comparison remains probe versus probe plus topology; simple-feature baselines and the PPT-required topology null remain. No additional diagnostics without prior review. |
| 2026-10-05 | review status | Draft/status metadata corrected after tags were removed. Subsequent review authorized recreating a single corrected protocol-v1.0 tag. Simple-feature baselines explicitly predict deception; joint probe + simple features + topology comparison has not run and is not added. |
| 2026-10-05 | corrected tag | Recreated protocol-v1.0 after review; protocol-v1.0.1 remains removed. Four configurations and draft agree on version1.0 and October5 lock date. No held-out scoring or attack training performed. |
