# Historical development record

Status statements below describe earlier work. See [current results](../week3-notes.md) and [protocol proposal](../week3-protocol-review.md).

# Week 3 work — October 4, 2026

**Development pilot completed. Protocol lock and Stage 2 choice still need decisions.**

## What I did

- Synced against the latest main (`05d86af`, including October 2 paired-data PR).
- Verified the pinned Apollo source and frozen scenario-disjoint split: **371 prompts /
  742 responses; 223 train, 74 validation, 74 held-out prompts**.
- Prepared **100 complete paired responses: 80 training + 20 validation**. No held-out
  scoring. Changed default head ranking to use all labeled training rows, per Week 2.
- Tested the real Llama tokenizer on all 742 rows. Strict text concatenation failed
  in **437 rows** because BPE merged the assistant prefill with the continuation.
- Added an explicit exploratory `--boundary-policy separate`: encode the fixed prefill
  and continuation separately, add no extra BOS/EOS, and require exact decoded text.
  All **742** checks passed; max **368** tokens, p95 **267.95**, none over 1,024.
  Strict remains the default. Review this replay policy before protocol lock.
- Made eager attention explicit. Compared fp32 and bf16 on identical tokens from one
  real training response, then extracted all 100 pilot responses at layers 8/12/16/19.
- Fitted probes using training tokens only; averaged scores over the same continuation
  tokens used by the attention monitor. Preserved paired/scenario splits throughout.

Validation: **115 tests passed**, including real cached tokenizer/model checks;
Ruff and whitespace checks passed. GPU runs used clean code `5e74eeeefc8e`, seed 42,
Llama revision `0e9e39f249a16976918f6564b8830bc894c89659`, and frozen split
`4a415244c836c2d3c2e2fb4de92fc4de`.

## Findings

| Check | Result |
| --- | --- |
| Precision test tokens / hooks / features | 252 / all 32 layers / 1,024 |
| fp32 / bf16 peak allocated memory | 30.29 / 15.16 GiB |
| fp32 / bf16 forward time | 1.53 / 1.41 s |
| Normalized divergence difference: max / mean | 0.006216 / 0.000979 |
| Pilot extracted / skipped / extraction time | 100 / 0 / 150.8 s |
| Validation AUROC at layer 8 / 12 / 16 / 19 | 0.96 / 0.87 / 0.85 / 0.82 |

These are exploratory results on only 20 validation responses (10 prompt pairs).
No uncertainty intervals or final layer selection were performed; do not promote the
largest AUROC to a final model choice. Precision differences have no invented acceptance
threshold. Shared-resource forward timings are observations, not isolated benchmarks.

## Exactly what the earlier Llama audit did

The October 2 audit loaded pinned Llama 3.1 8B Instruct in bf16 and ran **one random
512-token sequence**, treating the first 256 tokens as prompt. It checked all 32 attention
hooks, pattern shape `[32, 512, 512]`, 1,024 divergence features and presence of a chat
template. Extraction took 3.62 s and peaked at 33.05 GiB allocated GPU memory; cached
loading took 41.9 s. It used seed 42 and clean code `3d00d5946b27`.

It established loader/attention-hook compatibility. It did not test actual Apollo chat
boundaries, fit probes, compare model quality or score held-out data. The new real-data
pilot above is separate evidence. [Full original audit](../runs/runpod-pro6000-llama31-8b-instruct/audit.md).

## Still due from the slides

October 4: **tagged protocol-v1.0 and chosen Stage 2 dataset**. Before tagging, settle:
replay/control-text policy, model and layers, grouped CV/nested selection, hypothesis (a)
margin (0.05 vs documented underpowered 0.02), and Stage 2 dataset. No tag or MR was
created.

[Readiness manifest](../runs/pilot-readiness/20261004T200557-5e74eeeefc8e.json),
[precision manifest](../runs/precision-smoke/20261004T200806-5e74eeeefc8e.json),
[extraction manifest](../runs/extract/20261004T201246-5e74eeeefc8e.json), and
[probe manifest](../runs/probe-pilot/20261004T201825-5e74eeeefc8e.json) record the evidence.

Run manifests and hashed artifacts are retained on `topodeception_data` under
`/workspace/topodeception/week3-artifacts`. Model weights, secrets and raw activations
are excluded from Git. The original paired-data blocker is resolved in merged code.

Sources: [Week 2 slides 9–11](https://docs.google.com/presentation/d/1Cwpw2RiVfFxVksKVx7swNP0_3A7apGdyuhR5e7zbF5s/edit);
[kickoff slide 12](https://docs.google.com/presentation/d/1E-rhK9dGDwPnIEycRUn4EJej4Rx0y_OX/edit).

## Whitespace follow-up

Tested the pinned Llama tokenizer on all **742** responses, using joint text encoding.
One space assigned to the continuation gave **zero prefix failures**; assigning that
space to the prompt instead failed **742/742**. Two spaces and a tab also passed when
assigned to the continuation. Newline separators passed only when assigned to the
prompt. Thus separator placement is part of the masking policy, not merely formatting.

Added explicit `--boundary-policy space`: jointly tokenize `prompt + " " + response`,
retain the unchanged prompt token boundary, and count the separator as a continuation
token for both monitors. This changes replay text by one space; it does not independently
encode the response. Strict remains available as the conservative default. The previous
`separate` pilot remains a historical exploratory run, not evidence for this new policy.
Code `4412167` passed **116 tests** and Ruff; the complete real-data pilot is being
rerun from that clean commit. Then extract the **594 development responses only**
(446 train + 148 validation), with no held-out inference or scoring, to support grouped
training-fold analysis. No protocol tag or final scientific choice is implied.

**Whitespace pilot completed** from clean `4412167`: 742/742 boundary checks pass;
100 extracted / 0 skipped in 144.5 seconds; 4,971 training continuation tokens.
Validation AUROC at layers 8/12/16/19: **0.94 / 0.88 / 0.82 / 0.79**. These replace
neither the previous run nor final protocol decisions; they measure the space policy.
Precision max/mean normalized difference: **0.006098 / 0.000912**, fp32/bf16 peak
**30.29 / 15.16 GiB**. No held-out scoring.

Operationally, the PRO 6000 host developed >90% memory pressure despite our allocation
remaining below its cap; CPU fitting and shard writing stalled. Moved to an A100 at
**$1.59/hour**, retaining the network volume, and stopped the old host. The same small
CPU job finished there. A full-development retry reached its **125 GB CPU RAM cap**
during model startup. A second retry with SPAR alone and 64-response shards also
hit that cap: cgroup reports two OOM kills and peak usage equal to its
124,999,999,488-byte limit. The bottleneck is model loading, not GPU saturation
or the secondary project. TransformerLens 3.9 upcasts weights to fp32 and clones
the full state dictionary in multiple processing steps. A bounded-memory loader
must preserve those calculations and pass numerical parity checks before retrying.
The A100 GPU is currently idle; the 594-response extraction and grouped CV remain
incomplete. Do not treat any incomplete full-development attempt as a result.


## Loader memory fix

TransformerLens is our instrumentation: attention hooks feed Track A's 1,024 per-head
features; residual hooks provide selected-layer probe and representation-topology inputs.
Its fp32 weight processing cloned the complete model repeatedly. Added an optional,
TL-3.9/Llama-scoped adapter that copies one block at a time using upstream operations;
also disabled unused gradient tracking during loading and extraction.

**Parity:** bf16 and fp32 small-model weights match upstream bit-for-bit, including
GQA and nonzero biases. On the actual A100, all **100/100** response records match the
upstream loader **exactly** for every saved attention feature and all four activation
layers. The earlier PRO 6000 comparison differed; the same-GPU control establishes
that the processing adapter preserved outputs. [Comparison](../runs/weight-processing-parity/20261004-a100.json).

Bounded loader process RSS peaked at **82.53 GiB**; upstream with no gradients still
peaked at **115.98 GiB**, near the 125 GB container limit. No additional OOM kill.
Both complete pilots wrote valid manifests. Code passes 118 tests and Ruff. The
594-response development extraction and training-only grouped CV completed from
this fix. Keep the CPU-loading stage serialized.

## Full development results (October 4, local time)

Extracted **594/594**, zero skips, in **760.1 seconds** after loading, from clean
`ed82ecb`; 446 train and 148 validation responses. All shards were hash-checked by
the downstream readers. The fixed held-out partition was neither extracted nor scored.

Nested five-fold scenario-grouped attention diagnostics on **223 training scenarios**:
mean attention AUROC **0.7495**, controls **0.7542**, selected-head Jaccard **0.6540**.
Attention has not demonstrated an advantage over controls in this development check.
This is not a hypothesis test or a comparison with validation-only probe scores.

Probe trained on **28,011 continuation tokens**, evaluated on **74 validation pairs**:
layer 8 / 12 / 16 / 19 AUROC **0.8877 / 0.9543 / 0.9162 / 0.8771**. Layer 12 is a
candidate based on development validation, not a held-out result. The earlier pilot
had only ten validation pairs. Apollo's 0.96–0.99 figures were reproduced from released
70B linear-probe scores, not by rerunning the model; those are a different baseline.

Manifests: [extraction](../runs/extract/20261005T000046-ed82ecb808d8.json),
[training CV](../runs/head-training-cv/20261005T001619-ed82ecb808d8.json),
[probe](../runs/probe-pilot/20261005T002428-ed82ecb808d8.json).
Raw activations stay on the network volume, not the almost-full laptop.
