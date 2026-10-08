# Week 3 development results

October 5, 2026. [Protocol proposal](week3-protocol-review.md) · [Dataset audit](audits/stage2-review.md).

Every result below was recomputed end to end from pinned source files at clean commit `440c0441102d`, using the frozen dependency lock on an RTX PRO 6000. The [reproduction audit](audits/full-rerun-20261005.md) compares these results with the previously reported values and records the numerical differences.

## Matched validation comparison

Probe and augmentation use the same layer-12 training tokens and 74 validation scenario pairs. Training-only grouped CV selected 2 topology heads for the primary seed.

| Monitor | Validation AUC | 95% posterior interval |
| --- | ---: | --- |
| Linear probe | 0.9551 | [0.9221, 0.9790] |
| Probe + topology | 0.9533 | [0.9176, 0.9790] |
| Probe + simple features | 0.9543 | [0.9231, 0.9775] |
| Simple features alone | 0.7087 | [0.6538, 0.7656] |

Exploratory validation does not meet the proposed improvement criterion. The posterior probability of recovering at least 5% of the probe’s remaining AUC gap is **23.67%**. The 95% interval for the margin-adjusted gain is **[-0.01598, 0.00778]**, from 20,000 paired scenario Bayesian-bootstrap draws, conditional on fitted monitors. These are development observations; held-out scoring remains future work.

Provenance: code `440c0441102d`; seed 42; split `4a415244c836c2d3c2e2fb4de92fc4de`; 446 training responses / 28,011 tokens; 148 validation responses. [Fit manifest](../runs/augmentation-development/20261005T232953.447801Z-440c0441102d-seed42.json) · [Posterior manifest](../runs/development-posterior/20261005T234634.329488Z-440c0441102d-seed42.json). The head-count search covers 1–10 heads.

## Input and extraction checks

Joint tokenization with one response-side space passed all 742 Apollo boundary checks. The pinned bf16 Llama development extraction completed 594/594 responses with no skips. The bounded loader matched upstream outputs exactly on all 100 same-GPU pilot records. [Extraction](../runs/extract/20261005T231523.558416Z-440c0441102d-seed42.json) · [Loader parity](../runs/reproduction/20261005-440c044/loader-parity.json).

The training-CV attention AUC is 0.7493, from training-only nested CV. It cannot be subtracted from the validation probe AUC. [Training-CV manifest](../runs/head-training-cv/20261005T232810.414814Z-440c0441102d-seed42.json).

Layer-selection validation AUCs at layers 8/12/16/19 are 0.8870/0.9554/0.9167/0.8771; [probe manifest](../runs/probe-pilot/20261005T232745.559690Z-440c0441102d-seed42.json). Space-policy fp32/bf16 normalized topology differences have maximum 0.006098 and mean 0.000912; [precision manifest](../runs/precision-smoke/20261005T231343.295797Z-440c0441102d-seed42.json). The layer-selection script and the primary-comparison script fit independently with different training-row order; that produces a 0.000365 AUC difference at layer 12 on this rerun. Sorting the layer-selection inputs into the comparison order reproduces the primary probe AUC exactly; see the reproduction audit. No held-out features were extracted or scored.

## Three-seed comparison

The primary seed remains 42; seeds 43/44 are robustness checks, not candidates for picking a better result.

| Seed | Probe AUC | Augmented AUC (95% interval) | Criterion probability |
| --- | ---: | --- | ---: |
| 42 | 0.9551 | 0.9533 [0.9176, 0.9790] | 23.67% |
| 43 | 0.9551 | 0.9533 [0.9184, 0.9788] | 24.10% |
| 44 | 0.9551 | 0.9556 [0.9199, 0.9808] | 39.48% |

Fresh fit and posterior manifests exist separately for every seed. [42](../runs/development-posterior/20261005T234634.329488Z-440c0441102d-seed42.json) · [43](../runs/development-posterior/20261005T234634.330821Z-440c0441102d-seed43.json) · [44](../runs/development-posterior/20261005T234634.331276Z-440c0441102d-seed44.json). No seed meets the 95% criterion.

## Standalone Track A and null

Standalone Track A ranks heads by signed class-mean separation and averages normalized divergences; 1–10 heads are selected within grouped training CV. Augmentation retains its separate selection rule and joint linear fit. All scores below use the same 74 validation scenario pairs.

| Seed | Track A AUC (95% interval) | Null upper-tail fraction |
| --- | --- | ---: |
| 42 | 0.6406 [0.5778, 0.7036] | 0.0050 |
| 43 | 0.6373 [0.5773, 0.6987] | 0.0070 |
| 44 | 0.6406 [0.5792, 0.7034] | 0.0090 |

Each null has 1,000 within-scenario training-label swaps; head ranking/count selection is repeated. The reported fraction is `(1 + count(null AUC ≥ observed AUC))/1001`. It is a standalone training-label diagnostic, not evidence of incremental gain over the probe. Simple features alone score 0.7087; standalone topology does not outperform them.

Track A manifests: [42](../runs/track-a-development/20261005T234902.062734Z-440c0441102d-seed42.json) · [43](../runs/track-a-development/20261005T235024.257452Z-440c0441102d-seed43.json) · [44](../runs/track-a-development/20261005T235144.375882Z-440c0441102d-seed44.json). All use code `440c0441102d` and save their predictions and complete null distributions.

The earlier seed-43 fit manifest was overwritten by a concurrent filename collision. Its original environment and finish timestamp remain unrecovered; the full rerun supplies a new, independently recorded fit rather than reconstructing that missing metadata.
