# Week 3 development results

October 5, 2026. [Protocol proposal](week3-protocol-review.md) · [Dataset audit](audits/stage2-review.md).

## Matched validation comparison

Probe and augmentation use the same layer-12 training tokens and the same 74 validation scenario pairs. Training-only grouped CV selected two topology heads.

| Monitor | Validation AUC | 95% posterior interval |
| --- | ---: | --- |
| Linear probe | 0.9543 | [0.9211, 0.9786] |
| Probe + topology | 0.9518 | [0.9147, 0.9783] |
| Probe + simple features | 0.9540 | [0.9226, 0.9773] |
| Simple features alone | 0.7084 | [0.6537, 0.7654] |
| Historical exploratory residualization (excluded from protocol) | 0.9343 | [0.8904, 0.9675] |

Exploratory validation does not meet the proposed improvement criterion; this is a development observation, not held-out evidence. The posterior probability of recovering at least 5% of the probe’s remaining AUC gap is **19.84%**. The 95% interval for the margin-adjusted gain is **[−0.01668, 0.00698]**, from 20,000 paired scenario Bayesian-bootstrap draws, conditional on fitted monitors.

Provenance: code `846ce2b3d97a`; seed 42; split `4a415244c836c2d3c2e2fb4de92fc4de`; 446 training responses / 28,011 tokens; 148 validation responses. [Run manifest](../runs/augmentation-development/20261005T083328-846ce2b3d97a.json) includes source/shard hashes and prediction artifact. The CLI’s null head-count override means the configured value of 10 was used, as the ten CV entries confirm; permutation count was explicitly zero. The follow-up below supplies seeds 43/44 and the required standalone topology null.

## Input and extraction checks

Joint tokenization with one response-side space passed all 742 Apollo boundary checks. The pinned bf16 Llama development extraction completed 594/594 responses with no skips. The bounded loader matched upstream outputs exactly on all 100 same-GPU pilot records. [Extraction](../runs/extract/20261005T000046-ed82ecb808d8.json) · [Loader parity](../runs/weight-processing-parity/20261004-a100.json).

The earlier attention AUC of 0.7495 came from training-only nested CV and cannot be subtracted from the validation probe AUC. Historical pilots and operational findings are preserved in the [development archive](audits/week3-development-history.md).

## Status

RunPod artifacts have been retrieved locally and all listed compute Pods are stopped. The persistent volume remains intact. No held-out extraction/scoring has been performed. The corrected October5 protocol-v1.0 covers all three analyses and advance decision gates. Stage 2 preparation includes MASK and the published Liars knowledge-report subset; generation, labeling and target-token-limit exclusions follow protocol review.

[Posterior interval provenance](../runs/development-posterior/20261005T093018-147af0ff76b3.json): analysis commit `147af0ff76b3`, seed 42, same split and frozen development predictions.

## Three-seed follow-up

The primary seed remains 42; seeds 43/44 are robustness checks, not candidates for picking a better result.

| Seed | Probe AUC | Augmented AUC (95% interval) | Criterion probability |
| --- | ---: | --- | ---: |
| 42 | 0.9543 | 0.9518 [0.9147, 0.9783] | 19.84% |
| 43 | 0.9543 | 0.9518 [0.9158, 0.9781] | 20.09% |
| 44 | 0.9543 | 0.9551 [0.9191, 0.9804] | 39.92% |

[Follow-up analysis manifest](../runs/development-followup/20261005T134435.941574Z-a1e6417c3b48-seed42.json). No seed meets the 95% criterion.

## Standalone Track A and null

Standalone Track A ranks heads by signed class-mean separation and averages normalized divergences; 1–10 heads are selected within grouped training CV. Augmentation retains its separate selection rule and joint linear fit. All scores below use the same 74 validation scenario pairs.

| Seed | Track A AUC (95% interval) | Residualized Track A AUC | Null upper-tail fraction |
| --- | --- | ---: | ---: |
| 42 | 0.6392 [0.5766, 0.7021] | 0.5626 | 0.0050 |
| 43 | 0.6377 [0.5777, 0.6990] | 0.5488 | 0.0050 |
| 44 | 0.6392 [0.5781, 0.7019] | 0.5626 | 0.0080 |

Each null has 1,000 within-scenario training-label swaps; head ranking/count selection is repeated. The reported fraction is `(1 + count(null AUC ≥ observed AUC))/1001`. It is a standalone training-label diagnostic, not evidence of incremental gain over the probe. Simple features alone score 0.7084; standalone topology does not outperform them.

Track A source commit `562316f3d83e`; three manifests and predictions are in [runs/track-a-development](../runs/track-a-development). Probe follow-up source commit `8092d5c5bca6`. Seed 43’s fit manifest was overwritten by a concurrent second-resolution filename; its complete stdout and distinct predictions are preserved and cross-checked in the follow-up analysis. Its original environment/finish timestamp was not recovered. The manifest writer now uses full timestamp precision and seed; a collision regression test passes.
