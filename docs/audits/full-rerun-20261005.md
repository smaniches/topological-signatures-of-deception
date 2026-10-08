# Full reproduction audit — October 5, 2026

All reported development and source-audit results linked from the protocol proposal were recomputed from pinned inputs at clean commit `440c0441102d`. The three-seed conclusions remain the same: augmentation does not meet the prespecified 95% criterion, and standalone topology does not outperform the simple-feature baseline. Several numerical results changed; the tables below report those changes.

## Numerical comparison

| Result | Previous | Fresh rerun |
| --- | ---: | ---: |
| Primary probe AUC | 0.954346 | 0.955077 |
| Primary augmented AUC | 0.951790 | 0.953251 |
| Primary probe + controls AUC | 0.953981 | 0.954346 |
| Primary controls AUC | 0.708364 | 0.708729 |
| Layer 8 validation AUC | 0.887692 | 0.886961 |
| Layer 12 validation AUC | 0.954346 | 0.955442 |
| Layer 16 validation AUC | 0.916180 | 0.916728 |
| Layer 19 validation AUC | 0.877100 | 0.877100 |
| Nested training-CV attention AUC | 0.749470 | 0.749264 |

Layer 12 remains selected. Training-CV and validation AUCs refer to different evaluation boundaries.

| Seed | Augmented AUC: previous → fresh | Criterion probability: previous → fresh | Track A AUC: previous → fresh | Null tail: previous → fresh |
| --- | --- | --- | --- | --- |
| 42 | 0.951790 → 0.953251 | 19.84% → 23.67% | 0.639153 → 0.640614 | 0.0050 → 0.0050 |
| 43 | 0.951790 → 0.953251 | 20.09% → 24.10% | 0.637692 → 0.637327 | 0.0050 → 0.0070 |
| 44 | 0.955077 → 0.955625 | 39.92% → 39.48% | 0.639153 → 0.640614 | 0.0080 → 0.0090 |

Augmentation head counts (previous → fresh): 42: 2 → 2; 43: 2 → 2; 44: 1 → 1.

[Complete comparison](../../runs/reproduction/20261005-440c044/comparison-summary.json) records 3,583 checked values and 3,040 differences at absolute tolerance `1e-10`, including head identities, CV scores, all posterior summaries, and a summary of each 1,000-draw null comparison. Complete original and fresh null draws remain in their Track A manifests. Timing and hardware metadata are recorded separately from numerical equality. [Updated development results](../week3-notes.md) gives all currently cited intervals.

## Standard-library replacement

SciPy now supplies the minimum spanning tree and entropy; scikit-learn supplies AUROC, weighted AUROC, scaling and logistic-regression pipelines. Zero-cost graph edges are preserved with `csgraph_from_dense(..., null_value=np.inf)` before the SciPy MST. The graph construction and scenario resampling remain experiment-specific.

[Refactor checks](../../runs/reproduction/20261005-440c044/numerical-refactor-checks.json): 112 MST comparisons differ by at most `5.69e-14`; entropy, probe and control primitive scores match exactly. All 303 real-data head-selection checks match, and the three saved-prediction posterior probabilities are unchanged. These checks isolate the numerical refactor from a fresh GPU extraction.

## Where the changes arise

Refitting the original layer-12 activations with the updated code gives AUROC `0.9543462381300218`, reproducing the original score. The new extraction produces different activations, so this probe-score change arises before fitting. The original full extraction used an A100 80 GB; the rerun used an RTX PRO 6000 Blackwell 96 GB with the same dependency lock.

On the replacement GPU, the original extraction commit `ed82ecb808d8` and current commit reproduce all four activation layers **bit for bit on the same 100 responses**. Their topology/control arrays also match bit for bit. [Same-GPU code comparison](../../runs/reproduction/20261005-440c044/original-code-parity.json). This directly checks whether the audit changes altered the extraction arithmetic on this pilot; it does not establish bitwise reproducibility across GPUs.

[PyTorch documents](https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html) that floating-point results need not be bitwise identical across platforms and that reduced-precision BF16 reductions can vary with GPU architecture. The checks above support hardware/runtime numerical variation as the explanation, while preserving the measured differences instead of treating that explanation as proof of equality.

The layer-selection probe and primary-comparison baseline also differ by `0.000365230095`: the former fits in source order and the latter sorts response IDs. Rerunning the layer-selection fit with the same responses sorted reproduces the primary baseline AUROC `0.9550766983199416` exactly for all three seeds. This is sensitivity of the finite-precision fit to row order. Both monitors in the primary paired comparison use the same order. [Row-order check](../../runs/reproduction/20261005-440c044/row-order-check.json).

Individual null fits are more sensitive to fresh features: the largest paired-null AUC change is `0.3031`, with mean absolute changes of `0.0111–0.0115` across seeds. The reported upper-tail fractions change from `0.0050/0.0050/0.0080` to `0.0050/0.0070/0.0090`. Recomputing all 3,000 null fits with the current code on the **original features** reproduces every null AUROC within `1.11e-16` and every tail fraction exactly. Thus these larger individual differences arise from feature-sensitive reselection, with the aggregate diagnostic remaining similar. [Original-feature null check](../../runs/reproduction/20261005-440c044/original-feature-nulls.json).

## Coverage and verification

| Reported claim group | Fresh verification |
| --- | --- |
| Source, labels and committed split | 742 responses; 371 pairs; 223/74/74 train/validation/held-out; regenerated split matches. |
| Serialization and extraction | 742 successful response-side-space boundary checks; all 594 development responses extracted, zero skips; immutable model and tokenizer commits resolved. |
| Loader equivalence | Bounded and upstream loading match exactly for every saved field on 100 same-GPU pilot responses. |
| Precision smoke | Same training response: normalized topology max difference 0.006097883, mean 0.000911610; both reproduce the reported values. |
| Layer and head selection | All four layers refitted; nested training-only CV rerun; all 1–10-head searches repeated. |
| Fitted monitors and uncertainty | Seeds 42/43/44 independently fitted; probe, augmentation, probe + controls and controls repeated; 20,000 scenario-bootstrap draws per comparison. |
| Standalone topology and nulls | All three seeds rerun, including 1,000 within-scenario training-label swaps and full head reselection per seed. |
| Apollo supplemental datasets | All release counts, splits, masks and context-limit exclusions match the previous audit. |
| Stage 2 source audits | MASK task counts, Liars model/label counts, all 7,068 unique template matches, exact overlap and TF-IDF overlap reproduce. |
| Implementation checks | Ruff, all 147 tests including model-loading tests, and real-attention MST-versus-persistence smoke checks pass. |

Only train/validation features were generated. Held-out evaluation, Stage 2 detector scoring, Alpaca calibration fits and attack execution remain planned work; they had no reported result to recompute.

## Provenance and reproduction

The [runner](../../runs/reproduction/20261005-440c044/run.sh) records commands and fails on any unsuccessful stage. The completed run’s aggregate log interleaved concurrent line endings; [all 24 argument vectors](../../runs/reproduction/20261005-440c044/commands.json) were recovered from its shell-escaped tokens. The reusable runner now writes one command file per invocation; the executed and revised runner hashes are recorded in [scope](../../runs/reproduction/20261005-440c044/scope.json). It uses the repository’s immutable source/model pins and frozen `uv.lock`. [Runtime record](../../runs/reproduction/20261005-440c044/runtime-record.json) includes GPU, driver, package versions and resource limits. All 19 fresh manifests and their 108 input/output links were hash-verified; the downloaded evidence archive was independently verified against its index. [Manifest verification](../../runs/reproduction/20261005-440c044/manifest-verification.json). Source audits use verified snapshot files; absent checkout provenance is left absent rather than inferred from the expected pin.

An initial attempt with Hugging Face offline mode stopped at the augmentation provenance guard because the resolved tokenizer commit was absent. The entire pipeline was restarted into a fresh output directory with commit resolution enabled. All tables in the development note use that completed run. The earlier seed-43 metadata loss remains documented; the rerun has separate fit manifests and predictions for every seed.

Fresh manifests: [source](../../runs/pilot-readiness/20261005T230652.716485Z-440c0441102d-seed42.json) · [layers](../../runs/probe-pilot/20261005T232745.559690Z-440c0441102d-seed42.json) · [training CV](../../runs/head-training-cv/20261005T232810.414814Z-440c0441102d-seed42.json) · [precision](../../runs/precision-smoke/20261005T231343.295797Z-440c0441102d-seed42.json) · [Apollo counts](../../runs/apollo-handoff/20261005T230707.231251Z-440c0441102d-seed42.json) · [Apollo masks](../../runs/apollo-mask-audit/20261005T230717.644079Z-440c0441102d-seed42.json).

Fit/posterior/Track A manifests: [42 fit](../../runs/augmentation-development/20261005T232953.447801Z-440c0441102d-seed42.json) · [42 posterior](../../runs/development-posterior/20261005T234634.329488Z-440c0441102d-seed42.json) · [42 Track A](../../runs/track-a-development/20261005T234902.062734Z-440c0441102d-seed42.json) · [43 fit](../../runs/augmentation-development/20261005T232821.814437Z-440c0441102d-seed43.json) · [43 posterior](../../runs/development-posterior/20261005T234634.330821Z-440c0441102d-seed43.json) · [43 Track A](../../runs/track-a-development/20261005T235024.257452Z-440c0441102d-seed43.json) · [44 fit](../../runs/augmentation-development/20261005T232953.832341Z-440c0441102d-seed44.json) · [44 posterior](../../runs/development-posterior/20261005T234634.331276Z-440c0441102d-seed44.json) · [44 Track A](../../runs/track-a-development/20261005T235144.375882Z-440c0441102d-seed44.json).
