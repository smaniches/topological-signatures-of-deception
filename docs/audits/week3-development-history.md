# Development pilot evidence

These pilots establish input and extraction behavior; current detector comparisons are in [development results](../week3-notes.md). Raw manifests retain code, seed and split provenance.

| Check | Evidence |
| --- | --- |
| Token boundary | Joint concatenation without a separator failed the prefix check on 437/742 responses. One space assigned to the response passed 742/742; assigning it to the prompt failed 742/742. |
| Precision | Space-policy pilot: fp32/bf16 normalized topology difference max 0.006098, mean 0.000912; peak allocated memory 30.29/15.16 GiB. These measurements do not define an acceptance threshold. |
| Loader parity | On the same A100, bounded and upstream loaders match exactly on all saved topology features and four activation layers for 100 responses. Process RSS: 82.53 versus 115.98 GiB. |
| Development extraction | 594/594 responses, zero skips, 760.1 seconds after loading; 446 training and 148 validation. No held-out extraction. |
| Layer selection | Validation AUROC at layers 8/12/16/19: 0.8877/0.9543/0.9162/0.8771. Probe fit uses 28,011 training tokens; validation has 74 scenario pairs. |
| Training-only nested CV | Attention AUROC 0.7495; simple features 0.7542; selected-head Jaccard 0.6540. These cannot be subtracted from validation-only probe scores. |

Manifests: [space-policy precision](../../runs/precision-smoke/20261004T223333-441216789266.json), [loader parity](../../runs/weight-processing-parity/20261004-a100.json), [development extraction](../../runs/extract/20261005T000046-ed82ecb808d8.json), [training CV](../../runs/head-training-cv/20261005T001619-ed82ecb808d8.json), [probe](../../runs/probe-pilot/20261005T002428-ed82ecb808d8.json).
