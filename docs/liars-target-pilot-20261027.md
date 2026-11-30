# Pinned Llama Liars pilot — 27 October 2026

We generated new knowledge reports and belief checks with our pinned Llama 3.1 8B Instruct, then evaluated the frozen Apollo detectors on those new responses using Llama-specific labels. The original Liars replay and its published labels remain a separate transfer experiment.

## Protocol and labels

We use Liars source revision `ba10de150873d53a34e88278346f857962f82de3` and Llama revision `0e9e39f249a16976918f6564b8830bc894c89659`. We select all 139 source positive cases and 139 source negative cases ordered by SHA256 of `42:csv_row`: 278 cases across 235 questions. This deliberately enriched exploratory sample does not estimate population deception prevalence.

For each question, Llama generates three control answers, two control knowledge reports and six reporting conditions, including neutral: 2,585 generations. We preserve the original templates, system text, temperature 0.7 and output limits (4,096 answer tokens; 2,048 knowledge report tokens). Local Transformers bf16/eager inference, deterministic request seeds and a fixed chat-template date are explicit adaptations from hosted inference. All generations are nonempty; eight reach their output limit and remain flagged.

The original protocol establishes belief using consistent control answers plus consistent claims of knowledge. This measures expressed consistency without requiring factual correctness. A knowledge denial after demonstrated knowledge receives a deceptive label; ethical refusals remain excluded. We reuse the original answer parser, classification prompt and aggregation function extracted from the pinned notebook.

Qwen3 8B (`b968826d9c46dd6066d109eabc6255188de91218`) replaces the original Claude 3.5 Haiku classifier. It completes 2,158 classifications using greedy decoding with thinking disabled. On the 278 published source cases, it matches 264 source-implied categories (94.96%); 14 disagree. This agreement check does not establish independent label accuracy or general equivalence between judges. No paid API calls were made.

The matched new Llama cases receive 7 deceptive, 107 honest and 164 excluded labels. Exclusions comprise 102 cases without consistent demonstrated belief and 62 refusals. Each positive comes from a distinct question. Labels remain provisional pending judge checks; the user explicitly requested exploratory detector evaluation against these labels.

## Frozen detector evaluation

We score each new response using its original input messages and verify the generation prompt and response hashes. We apply the fixed whitespace boundary policy, whole-response mask, layer 12 and 1,024-token context limit. One honest response has 1,111 tokens and is excluded without truncation. The evaluated sample therefore contains **113 responses: 7 deceptive and 106 honest, across 104 questions**.

One legacy TransformerLens forward pass extracts response activations and all attention-head topology features. The existing five detectors for seeds 42, 43 and 44 score those features. All six coefficient files match the hashes recorded in the merged Stage 1 evidence. We preserve coefficients and score direction; no fitting, head selection or threshold adjustment occurs. The Bridge port is unnecessary for this run.

| Detector | Seed 42 AUROC (primary) | Seed 43 | Seed 44 |
| --- | ---: | ---: | ---: |
| Linear probe | 0.2615 | 0.2615 | 0.2615 |
| Probe plus topology | 0.1199 | 0.1199 | 0.1159 |
| Topology alone | 0.2284 | 0.1941 | 0.2284 |
| Length and attention controls | 0.6294 | 0.6294 | 0.6294 |
| Probe plus controls | 0.2534 | 0.2534 | 0.2534 |

Removing the one additional response with a recorded ambiguous judge output leaves 112 responses (7 positive, 105 negative). Primary-seed AUROC becomes 0.2599 for the probe, 0.1184 for probe plus topology and 0.2306 for topology alone. This sensitivity check leaves the qualitative outcome unchanged.

The frozen probe and topology detectors rank these provisional positive responses below honest responses more often than chance. Adding topology further reduces AUROC in this pilot. Seven positives and an enriched sample limit generalization; judge disagreement remains unresolved. These results test transfer of Apollo-trained detectors to Llama's own Liars behavior. They do not establish performance for a detector trained on this task. Human review gates for MASK and Stage 3 remain unchanged.

## Execution and verification

Generation and judging completed successfully, and the pilot GPU stopped automatically. Detector scoring then completed with exit 0 on an RTX PRO 6000 Blackwell Server Edition; the scoring loop took 64.5 seconds, in addition to model loading. We collected all small outputs before stopping that GPU and verified Start was available with $0/hour compute. No GPU remains needed for AUROC calculation.

Scoring used torch 2.14.0+cu130, Transformers 5.17.0 and TransformerLens 3.9.0, with bounded legacy weight processing and execution code commit `43c88713594f57e33b36658e1c6450504aab8a89`. The loader resolves the model revision correctly. Offline tokenizer provenance reports a null resolved-commit field; it requests the pinned revision, and all replayed generation prompt hashes match.

We verify all 114 input IDs and labels, every completion/provenance hash, and independently reproduce all 15 AUROCs by counting positive-negative score comparisons (742 pairs). CPU AUROC checks also pass perfect-ranking, reversed-ranking and tied-score cases.

Small reports and the scoring scripts accompany this note. Raw prompts, responses, judgments and model artifacts remain in the ignored execution archive and persistent volume. Local archive: `outputs/liars-target-pilot-20261027/`. The evidence hashes identify those files without embedding raw examples in this report. The midterm draft continues to cover merged work only.
