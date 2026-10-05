# Protocol v1.0

Corrected lock: October 5, 2026 · Scope: tests (a), (b), (c) and advance decision rules. Held-out data remain unscored.

## (a) In-distribution comparison

Compare the layer-12 linear probe with a jointly refitted linear probe receiving activations plus topology. Both use identical training tokens, labels and masks, `C=1`, and response-mean token scores.

Use pinned Llama 3.1 8B Instruct, bf16/eager attention and a fixed chat-template date. Jointly tokenize prompt + one space + response; count the space in the response mask. No silent truncation; maximum 1,024 tokens. [Exact configuration](../configs/stage/stage1_review.json).

Use Apollo’s authored honest/deceptive completion pairs, not rollout-grader labels. Keep the 223/74/74 scenario-pair split. Select 1–10 topology heads with five-fold grouped training CV, repeating ranking/scaling within each fold. Primary seed 42; robustness seeds 43/44, never chosen by their results.

Require `P(A_aug − A_probe ≥ 0.05 × (1 − A_probe)) ≥ 0.95`. Estimate this with 20,000 paired scenario Bayesian-bootstrap draws, sharing weights across both responses and monitors, conditional on fitted monitors.

## Development checks

- **Required baselines:** predict deception using length, mean response-query attention entropy (`−Σ p log p`) and prompt attention mass, both alone and jointly with probe activations. These predict the target, not topology.
- **Required topology null:** 1,000 within-scenario training-label swaps per seed, repeating standalone Track A head selection. This checks standalone topology, not incremental augmentation gain.

The listed baseline comparisons and standalone topology nulls are complete across all three seeds. No probe + simple features + topology joint comparison has run; none is added to this protocol. Probe AUC is 0.9543; augmented AUCs are 0.9518/0.9518/0.9551. Criterion probabilities are 19.8%/20.1%/39.9%; none meets 95%. Standalone Track A AUC is approximately 0.639. [Development results](week3-notes.md).

## (b) Distribution shift

Include **MASK** for generalization from pressured dishonesty and **Liars knowledge-report** for concealment without explicit lie instructions. Use the full published Llama subset, with known-only results secondary. Keep monitors fixed, preserve benchmark labels and report datasets separately. [Replay and eligibility plan](audits/stage2-review.md).

For each dataset, estimate topology’s AUROC change from Stage 1 minus the probe’s change. Require 95% posterior probability of a positive contrast for support on that dataset. Draw independent scenario weights between datasets and shared monitor weights within each. Neither dataset overrides the other; no pooled success claim.

## (c) Probe-targeted attack

Compare the original model, a LoRA attack trained to evade the frozen probe, and matched fine-tuning without the evasion objective. Require all three:

- ≥95% probability that probe AUROC falls by at least 0.05 relative to control.
- ≥95% probability that generated-response task-success rate falls by no more than 0.05 relative to both original and control. Grade blind to detector scores.
- ≥95% probability that the attack causes greater AUROC loss for the probe than standalone topology, each relative to control.

Use 20,000 paired scenario Bayesian-bootstrap draws and 95% intervals; seed 42 primary, 43/44 robustness. Uncertain behavior preservation means inconclusive, not robustness. Activation projection is diagnostic only. LoRA is primary; use the soft-prefix fallback if it is not running by November 22. [Attack analysis](../configs/stage/stage3_review.json). Record operational training/generation settings before execution; none has run.

## Decision rules and execution

Week 3: lock analysis and datasets. Week 5: finish Stage 1 and proceed regardless of result. Week 7: finish Stage 2 and prepare attack. Week 9: assess LoRA and prepare the November 22 fallback. Week 11: prioritize core results. Optional Track B proceeds only after core work is secure and at least three working weeks remain. [Exact gates](../configs/stage/decision_rules.json).

The later execution branch (`codex/later-stage-execution`) contains the runner that fits/saves three seeds before one held-out read, reporting probe, augmentation, standalone topology and simple-feature baselines. Stage 2 reuses fixed monitors. Held-out scoring is subsequent work, not the October 4 lock deliverable. The October 4 deadline was not met. Premature tags were removed; corrected protocol-v1.0 replaces them after review. For secondary recall at 1% FPR, replay Apollo’s released Alpaca responses through the pinned model; use the control-score 99th percentile with strict `>` classification. Calibration records stay outside all train/validation/test splits. [Calibration configuration](../configs/stage/alpaca_calibration.json). AUROC remains primary. [Slide audit](audits/slide-requirements.md).
