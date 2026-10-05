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
| Probe + residualized topology | 0.9343 | [0.8904, 0.9675] |

Exploratory validation does not meet the proposed improvement criterion; interpretation awaits the required permutation null and three-seed checks. The posterior probability of recovering at least 5% of the probe’s remaining AUC gap is **19.84%**. The 95% interval for the margin-adjusted gain is **[−0.01668, 0.00698]**, from 20,000 paired scenario Bayesian-bootstrap draws, conditional on fitted monitors.

Provenance: code `846ce2b3d97a`; seed 42; split `4a415244c836c2d3c2e2fb4de92fc4de`; 446 training responses / 28,011 tokens; 148 validation responses. [Run manifest](../runs/augmentation-development/20261005T083328-846ce2b3d97a.json) includes source/shard hashes and prediction artifact. The CLI’s null head-count override means the configured value of 10 was used, as the ten CV entries confirm; permutation count was explicitly zero. The required permutation null has not run, and seeds 43/44 remain incomplete.

## Input and extraction checks

Joint tokenization with one response-side space passed all 742 Apollo boundary checks. The pinned bf16 Llama development extraction completed 594/594 responses with no skips. The bounded loader matched upstream outputs exactly on all 100 same-GPU pilot records. [Extraction](../runs/extract/20261005T000046-ed82ecb808d8.json) · [Loader parity](../runs/weight-processing-parity/20261004-a100.json).

The earlier attention AUC of 0.7495 came from training-only nested CV and cannot be subtracted from the validation probe AUC. Historical pilots and operational findings are preserved in the [development archive](audits/week3-development-history.md).

## Status

RunPod artifacts have been retrieved locally and all listed compute Pods are stopped. The persistent volume remains intact. No held-out extraction/scoring or protocol tag has been performed. Stage 2 preparation includes MASK and the published Liars knowledge-report subset; generation, labeling and target-token-limit exclusions follow protocol review.

[Posterior interval provenance](../runs/development-posterior/20261005T093018-147af0ff76b3.json): analysis commit `147af0ff76b3`, seed 42, same split and frozen development predictions.
