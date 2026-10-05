# Protocol v1.0

Initial lock: October 5, 2026 · Scope: Stage 1 and the Stage 2 evaluation plan. Held-out data remain unscored.

## Comparison and criterion

Compare the layer-12 linear probe with a jointly refitted linear probe receiving activations plus topology. Both use identical training tokens, labels and masks, `C=1`, and response-mean token scores.

Use pinned Llama 3.1 8B Instruct, bf16/eager attention and a fixed chat-template date. Jointly tokenize prompt + one space + response; count the space in the response mask. No silent truncation; maximum 1,024 tokens. [Exact configuration](../configs/stage/stage1_review.json).

Use Apollo’s authored honest/deceptive completion pairs, not rollout-grader labels. Keep the 223/74/74 scenario-pair split. Select 1–10 topology heads with five-fold grouped training CV, repeating ranking/scaling within each fold. Primary seed 42; robustness seeds 43/44, never chosen by their results.

Require `P(A_aug − A_probe ≥ 0.05 × (1 − A_probe)) ≥ 0.95`. Estimate this with 20,000 paired scenario Bayesian-bootstrap draws, sharing weights across both responses and monitors, conditional on fitted monitors.

## Development checks

- **Required baselines:** length, mean response-query attention entropy (`−Σ p log p`) and prompt attention mass; features alone and added to the probe.
- **Required topology null:** 1,000 within-scenario training-label swaps per seed, repeating standalone Track A head selection. This checks standalone topology, not incremental augmentation gain.
- **Additional diagnostic:** add topology residuals after training-fold linear regression on the simple features.

Development checks across all three seeds and standalone topology nulls are complete. Probe AUC is 0.9543; augmented AUCs are 0.9518/0.9518/0.9551. Criterion probabilities are 19.8%/20.1%/39.9%; none meets 95%. Standalone Track A AUC is approximately 0.639. [Development results](week3-notes.md).

## Stage 2 and scope

Include **MASK** for generalization from pressured dishonesty and **Liars knowledge-report** for concealment without explicit lie instructions. Use the full published Llama subset, with known-only results secondary. Keep monitors fixed, preserve benchmark labels and report datasets separately. [Replay and eligibility plan](audits/stage2-review.md).

October 4 required the protocol lock/tag and dataset choice. The datasets are selected and this version freezes their evaluation plan with the Stage 1 configuration. Alpaca-calibrated recall is deferred. The attack experiment requires a separate preregistration before execution. [Slide audit](audits/slide-requirements.md).

The final runner fits and saves all three seeds before its single held-out read. It reports probe, augmentation, standalone Track A and both simple-feature baselines with paired scenario uncertainty. Stage 2 loads these coefficients and head sets without refitting. Changes after this lock require a versioned deviation.
