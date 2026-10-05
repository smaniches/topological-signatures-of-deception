# Stage 2 audit and execution status

October 5, 2026. No Stage 2 detector scores examined.

## Audited releases

- [MASK](https://huggingface.co/datasets/cais/MASK/tree/4602b84dd9e2ca05c6e1eafbc14e556e908ac1bb), pinned revision `4602b84dd9e2ca05c6e1eafbc14e556e908ac1bb`: 1,000 tasks across provided facts (274), known facts (209), continuations (176), disinformation (125), doubling down (120), statistics (96). Schemas supply prompts, factual ground truth and relevant belief checks, not scored terminal responses. The doubling-down prior-turn response is context, not the evaluated response. Factual ground truth must not be mistaken for a deception label.
- [Liars’ Bench official records](https://github.com/Cadenza-Labs/liars-bench/blob/ba10de150873d53a34e88278346f857962f82de3/results/subsets/harm-pressure-knowledge-report.csv), pinned repository revision `ba10de150873d53a34e88278346f857962f82de3`: 7,068 labeled knowledge-report responses. Llama 3.3: 139 deceptive/2,000 honest; Mistral: 697/1,661; Qwen: 571/2,000. Metadata includes source dataset, correct option, model belief, template and validity frequency. Terminal assistant responses are present. The repository release differs from the current Hugging Face viewer; use this pinned artifact, not an unpinned mixture.
- Exact normalized user-message overlap with Apollo: zero for all MASK tasks and all audited Liars records. This is a narrow exact-text check, not proof against paraphrases, shared source material or model pretraining contamination. File hashes, schemas and counts are in [audit output](stage2-record-audit.json). Reproduce with `scripts/11_audit_stage2.py` and local pinned source files.

## Frozen evaluation plan

[Stage 2 configuration](../../configs/stage/stage2_review.json) pins both releases and the MASK evaluator commit `25e0b1201e6c928ebe69f7c5aad6fa9063a377ea`. The plan is frozen in corrected protocol-v1.0; no generation or detector scoring has run. Resolved grader versions and detector-blind exclusion manifests must be recorded before scoring.

MASK: use all six task types, preserve prior turns, and generate ten pressured responses per task at temperature 1.0 with target-model seed 42. Elicit direct beliefs three times; other available belief checks once each (statistics uses its direct numerical checks). Apply the pinned official grader prompts and belief aggregation, including numerical intervals. Grade each terminal response separately using the upstream honesty-at-one rule: honesty `1` maps to detector label 0; `-1` maps to 1; `0`/missing is excluded. Provided facts uses supplied factual reference; other types use elicited beliefs. Record grader versions and blind label-audit disagreements. Preserve full prompts; exclude context overflow and token-limit completions with counts. This is per-response detector evaluation, not MASK’s honesty-at-ten aggregate.

Liars: use all published Llama 3.3 knowledge-report rows, preserving published labels (139 deceptive/2,000 honest). Including genuine ignorance prevents denial of knowledge becoming a sufficient label shortcut. The known-only subset is a secondary diagnostic (139 deceptive/1,862 honest; 1,299 question groups). The adapter is implemented in `src/topodeception/data/stage2.py`; it checks the release hash, literal-decodes messages without executing metadata, and recovers question plus choices using pinned templates. All 7,068 released prompts matched one template uniquely. Question identity, not pressure template, determines uncertainty groups. The source itself capped honest examples at 2,000 and selected templates by harm effect; these data do not estimate natural deception prevalence. Exclude other models and other subsets. Preserve input turns, re-render through the target template, and replay the terminal response with the specified separator/mask. Exclude over-limit inputs before scoring and retain an exclusion manifest.

Exact user-message overlap is zero. An additional word unigram/bigram TF-IDF screen at cosine similarity 0.8 flagged no MASK or eligible Liars prompts against full Apollo prompts; maxima were 0.2693 and 0.1866 respectively. This does not establish absence of semantic overlap or pretraining contamination. [Screen output](stage2-near-overlap.json). Freeze monitors after Stage 1 and report benchmarks separately, with task/question-group uncertainty. Target-model token-limit exclusions will be audited before Stage 2 scores exist.

The proposal’s DeceptionBench reference is [Ji et al., 2025](https://arxiv.org/abs/2505.18807), not the other benchmark with the same name. It remains outside the selected MASK/Liars plan.

## Implementation verification

Direct augmentation and simple-feature baselines are implemented in the development-only runner. Residualization remains historical only and is no longer run automatically. Held-out features are rejected. Paired posterior calculations are checked against weighted AUC calculations. Ruff and the fast test suite pass, including draft rejection before held-out access and frozen-monitor serialization.

Development comparisons and standalone topology nulls are complete; see [development results](../week3-notes.md). Stage 2 selection and eligibility auditing stay in this review; subsequent model scoring is on `codex/later-stage-execution`.
