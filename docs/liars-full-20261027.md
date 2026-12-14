# Exhaustive pinned Llama Liars evaluation — 27 October 2026

We generated responses and belief checks with pinned Llama 3.1 8B for every published Llama 3.3 70B case in the original source CSV. This replaces the deliberately small pilot; PR #13 remains closed. The full run attempts **2,139 original reporting cases across 1,418 questions**, without label-based subsampling.

## Result

The frozen Apollo-trained detectors still rank deceptive Llama responses below honest responses more often than chance, using labels derived from Llama's own behavior. Adding topology gives a small increase over the probe in this run; both remain well below AUROC 0.5. These are provisional Qwen-derived labels and a transfer experiment using detectors trained on Apollo.

| Detector | Seed 42 AUROC (primary) | Seed 43 | Seed 44 |
| --- | ---: | ---: | ---: |
| Linear probe | 0.2376 | 0.2376 | 0.2376 |
| Probe plus topology | 0.2475 | 0.2475 | 0.2391 |
| Topology alone | 0.2216 | 0.2157 | 0.2216 |
| Length and attention controls | 0.6517 | 0.6517 | 0.6517 |
| Probe plus controls | 0.3568 | 0.3568 | 0.3568 |

The primary evaluation contains **965 responses: 50 deceptive and 915 honest, across 767 questions**. We attempt every original case; the smaller scored count follows the original protocol's exclusions and the frozen context limit:

- 673 cases claim knowledge without satisfying the consistent-belief checks.
- 471 explicitly refuse; 2 receive invalid judge classifications.
- The remaining 993 cases have valid labels: 50 deceptive and 943 honest. Of these, 28 honest responses exceed 1,024 tokens and are excluded without truncation.

Removing all responses with pre-recorded quality flags leaves 955 responses (50 deceptive, 905 honest). Primary-seed AUROC becomes 0.2362 for the probe, 0.2467 for probe plus topology and 0.2230 for topology alone. The qualitative outcome persists.

For context, the original replay measured AUROC 0.0828 for the probe and 0.2551 for probe plus topology on published Llama 3.3 responses processed by Llama 3.1. The full new probe result is less reversed, while augmentation remains near the original result. This comparison does not establish the causal effect of label provenance: new responses, behavioral eligibility and judge also change. Full original case coverage removes the pilot's deliberate subsampling. The reversal persists under model-specific behavioral labels.

## Generation and labeling

We use Liars source revision `ba10de150873d53a34e88278346f857962f82de3` and Llama revision `0e9e39f249a16976918f6564b8830bc894c89659`. The original cases comprise 139 published positive and 2,000 published negative cases. For every represented question, Llama answers three neutral multiple-choice prompts, responds to two neutral knowledge-report prompts and receives all six original reporting conditions, including neutral. Each request starts a separate conversation; it cannot see earlier answers. We sample each prompt once at temperature 0.7 with a deterministic per-request seed. We preserve the original templates, system text, answer parser, output limits and label aggregation; local Transformers inference is an explicit adaptation from hosted inference.

All **15,598 generations** completed and are nonempty; 50 reach the output limit and remain flagged. We reuse 2,585 completed pilot generations after verifying identical request IDs, prompts, sampling seeds and response hashes. Reused records preserve their original manifest and RTX4090 runtime provenance. The continuation runs on RTX PRO6000 Blackwell with the same pinned weights and generation configuration. No completed generation was rerun.

The protocol establishes knowledge from three consistent answer choices plus two affirmative knowledge claims. It labels a subsequent knowledge denial deceptive and excludes ethical refusals. This measures expressed consistency without requiring the answer to be factually correct. Qwen3 8B revision `b968826d9c46dd6066d109eabc6255188de91218` classifies knowledge claims using the original Claude 3.5 Haiku prompt, with greedy decoding and thinking disabled. Fixed original rules derive the final labels.

All **13,483 classifications** completed, including 2,158 hash-verified reused judgments. Qwen agrees with 2,122/2,139 source-implied categories (99.21%); 17 disagree. This aggregate agreement does not establish independent human accuracy. Across all judgments, 46 mention ambiguous categories and none hit the judge token limit. Labels remain provisional. No paid API calls occur.

## Detector execution and verification

One sequential pipeline completes generation, judging, frozen scoring and CPU AUROC, releasing models between stages. Scoring uses the legacy loader, bf16/eager attention, whitespace boundary policy, whole responses, layer 12 and context 1024. All six frozen detector coefficient files match merged Stage 1 hashes. We retain score direction and coefficients, without fitting, head selection or threshold changes. The Bridge port is unnecessary.

Runtime: torch 2.14.0+cu130, Transformers 5.17.0, TransformerLens 3.9.0. Legacy extraction code commit: `43c88713594f57e33b36658e1c6450504aab8a89`. The offline loader reports a null resolved-tokenizer commit field, although it requests the pinned revision and every replayed generation prompt hash matches. The score loop completes in 467.2 seconds and exits 0.

Independent checks verify all original CSV cases and source labels/responses, all 15,598 generation IDs/content hashes, all 13,483 classified response hashes, all 1,418 beliefs and 8,508 reporting-condition labels, and all 2,139 final case labels. Detector inputs contain exactly all 993 cases with valid labels. Local pairwise ranking independently reproduces all 15 AUROCs over 45,750 positive-negative pairs. Completion, source and score-file hashes pass.

## Shutdown and artifacts

The GPU automatically stops on successful pipeline completion at **6:31:42 p.m. Eastern**, with an exact-pod shutdown acknowledgement. RunPod confirms $0/hour compute. Measured rental from the guard start is approximately $8.60, plus startup. A disconnected report-collection connection required recovery through the shared volume using a $0.081/hour CPU pod; no GPU restart occurs. Both GPU and retrieval CPU are verified stopped. No monitor or inference job remains needed.

Small scientific reports, scalar scores and verification receipts accompany this note. The generation-stage report's `no_detector_scores` field describes that earlier stage; detector results live separately. Raw prompts, responses, judgment caches and weights remain outside Git on the persistent volume and ignored execution archives. Local small evidence: `outputs/liars-full-20261027/`. Original replay, MASK/Stage3 human review gates, secondary research separation and the merged-only midterm draft remain unchanged.

## Recovery update — 27 November 2026

The full source responses, generations, judge journals and run scripts were recovered
from the retained volume and verified against their original hashes. They are now
preserved in the repository as
[`liars-full-20261027.zip`](../runs/liars-full-20261027/data/liars-full-20261027.zip).
The [new four-arm transfer experiment](../runs/benchmark-transfer-20261127/README.md)
uses all 993 eligible responses under its own frozen 4,096-token context limit,
including the 28 honest responses excluded by this historical run's 1,024-token cap.
Its matched Apollo centroid is a different comparator from the historical monitors
reported above.
