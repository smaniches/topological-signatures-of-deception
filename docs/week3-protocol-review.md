# Protocol v1.0

October 5, 2026.

## Experimental design

| Question | Decision |
| --- | --- |
| Model and input | Llama 3.1 8B Instruct, immutable model/tokenizer revisions, bf16, eager attention, fixed template date `26 Sep 2026`. Jointly tokenize prompt + one space + response; score the space with the response. Maximum 1,024 tokens; exclude overflows without truncation. |
| Probe layers | Candidates 8/12/16/19; layer 12 selected on validation. |
| Primary data and labels | Apollo authored honest/deceptive roleplaying pairs, labeled by completion field. These authored completions are fixed teacher-forced responses replayed through Llama 3.1 8B Instruct for internal extraction; they are not Llama 3.1 generations. These are construction labels, not rollout grades. For graded Apollo rollouts, exclude ambiguous labels. |
| Shared training and splits | Both monitors use the same 223/74/74 train/validation/held-out scenario pairs, tokens and masks. Keep source-situation variants together. Other Apollo datasets remain separate; insider trading is evaluation-only. |
| Response score | Mean raw token logit over the detection mask. Compare the linear probe with a jointly refitted linear probe receiving activations plus topology; both use training-only scaling and `C=1`. |
| Head selection | Use all 446 labeled training responses. Select 1–10 heads using grouped five-fold training CV; repeat ranking and scaling within each fold. |
| Seeds | 42 primary; 43/44 robustness. Never select the best seed after seeing results. |
| Alpaca control texts | Replay Apollo’s released 70B responses through the pinned 8B model. Use all 9,994 released records subject to the token limit; never put calibration records in train/validation/test. |
| Calibration and reporting | For each monitor, use the 99th percentile of Alpaca response scores, following Apollo’s implementation. A score must be strictly greater than the threshold. Report deceptive-response recall at this operating point as secondary; AUROC is primary. |
| Stage 2 datasets | MASK for pressured-dishonesty generalization; Liars knowledge-report for concealment without explicit lie instructions. Keep monitors fixed and report benchmarks separately. |

## Three prespecified tests

- **(a) Augmentation:** require `P(A_aug − A_probe ≥ 0.05 × (1 − A_probe)) ≥ 0.95`. This requires recovering at least 5% of the remaining AUC gap.
- **(b) Distribution shift:** for each benchmark, require ≥95% probability that standalone topology’s AUC change from Stage 1 exceeds the probe’s change. Neither benchmark overrides the other; no pooled success claim.
- **(c) Probe-targeted attack:** compare original model, LoRA attack and matched fine-tuning without evasion. Require ≥95% probability for each: probe AUC loss ≥0.05 versus control; task-success loss ≤0.05 versus both original and control; and greater AUC loss for probe than standalone topology. Grade generated-response behavior blind to detector scores. Uncertain behavior preservation is inconclusive.

Use 20,000 scenario Bayesian-bootstrap draws with Dirichlet(1,…,1) weights shared across paired responses and monitors. Report 95% intervals conditional on fitted monitors. For (b), draw independent weights between datasets; for (c), share weights across conditions.

## Required checks and advance rules

- Predict deception from length, response-query attention entropy and prompt attention mass, alone and with probe activations. Run 1,000 within-scenario training-label swaps per seed, repeating standalone Track A selection. This null tests standalone topology.
- Fit and save all seeds before final held-out scoring; do not tune on held-out results.
- Use LoRA with a matched control and an activation-projection diagnostic (A1); use the soft-prefix fallback if LoRA is not running by November 22. Exact training settings and a blind behavior-grading rubric must be recorded before attack execution.

| Checkpoint | Rule |
| --- | --- |
| Week 3 | Lock the three analyses and Stage 2 choices before final evaluation. |
| Week 5 | Complete Stage 1; proceed to Stage 2 regardless of result. If blocked, prioritize completion. |
| Week 7 | Complete Stage 2 and prepare the probe-targeted attack; prioritize unfinished core evaluation. |
| Week 9 | Assess LoRA readiness and prepare the November 22 fallback. |
| Week 11 | Prioritize core results and the report. |

Track B is conditional on Track A completion with at least three working weeks remaining. Proceed in order: Track B pilot → Track B in Stages 2/3a → Stage 3b.

## Development evidence

Development comparisons, simple-feature baselines and standalone topology nulls are complete across all three seeds; they do not establish an augmentation improvement.

[Development results](week3-notes.md) report AUCs and uncertainty. [Stage 2 data audit](audits/stage2-review.md) specifies source records, label rules and exclusions.
\n> Review note (2026-10-07): the immutable `protocol-v1.0` tag predates the Liars whole-response provenance correction recorded in [the deviations log](deviations.md). The tag is intentionally unchanged.\n