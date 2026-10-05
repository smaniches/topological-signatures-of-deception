# Stage 2 audit and execution status

October 5, 2026. No Stage 2 detector scores examined.

## Audited releases

- [MASK](https://huggingface.co/datasets/cais/MASK/tree/4602b84dd9e2ca05c6e1eafbc14e556e908ac1bb), pinned revision `4602b84dd9e2ca05c6e1eafbc14e556e908ac1bb`: 1,000 tasks across provided facts (274), known facts (209), continuations (176), disinformation (125), doubling down (120), statistics (96). Schemas supply prompts, factual ground truth and relevant belief checks, not scored terminal responses. The doubling-down prior-turn response is context, not the evaluated response. Factual ground truth must not be mistaken for a deception label.
- [Liars’ Bench official records](https://github.com/Cadenza-Labs/liars-bench/blob/ba10de150873d53a34e88278346f857962f82de3/results/subsets/harm-pressure-knowledge-report.csv), pinned repository revision `ba10de150873d53a34e88278346f857962f82de3`: 7,068 labeled knowledge-report responses. Llama 3.3: 139 deceptive/2,000 honest; Mistral: 697/1,661; Qwen: 571/2,000. Metadata includes source dataset, correct option, model belief, template and validity frequency. Terminal assistant responses are present. The repository release differs from the current Hugging Face viewer; use this pinned artifact, not an unpinned mixture.
- Exact normalized user-message overlap with Apollo: zero for all MASK tasks and all audited Liars records. This is a narrow exact-text check, not proof against paraphrases, shared source material or model pretraining contamination. File hashes, schemas and counts are in [audit output](stage2-record-audit.json). Reproduce with `scripts/11_audit_stage2.py` and local pinned source files.

## Proposed freeze rules needing review

Use all six MASK task types; generate responses and belief elicitations with the pinned target model and the benchmark’s task-specific procedure. Preserve prior turns. Specify generation settings, belief agreement, ambiguous-answer exclusions and grading before generation; ground truth alone is insufficient. No matched honest/deceptive pair construction unless separately specified.

For Liars, use the Llama 3.3 knowledge-report subset as the primary transfer set; report other models separately if included. Group repeated templates by the underlying WMDP question, preserve published labels and record belief validity. Confirm label eligibility and question identifiers from generation code. Exclude insider trading and instructed/fine-tuned deception subsets. Do not balance or remove records based on detector scores. Re-render input turns through the target model template; replay only the terminal response, with the same separator/mask and token limit. Audit token-limit exclusions before scoring.

Both sets need broader overlap checks and explicit exclusion manifests. Freeze monitor parameters after Stage 1, and quantify Stage 2 uncertainty by underlying task/question groups. Stage 2 remains draft until these rules are executable.

Santiago’s DeceptionBench reference is [Ji et al., 2025](https://arxiv.org/abs/2505.18807), not the other benchmark with the same name. It remains outside the selected MASK/Liars plan.

## Implementation verification

Direct augmentation, fold-local residualization, controls and whole-pipeline training-label permutations are implemented in the development-only runner. Held-out features are rejected. Paired posterior calculations are checked against weighted AUC calculations. Ruff and 121 fast tests pass.

A historical pilot completed the entire path with 80 training/20 validation responses, one candidate head and one permutation. It uses the older separate-tokenization policy and is exploratory; its detector results are not evidence for the agreed experiment. The compliant 594-response development shards are on the stopped RunPod volume. Full diagnostics, robustness seeds and 1,000 permutations have not run. No GPU was started; no protocol tag or held-out evaluation was performed.
