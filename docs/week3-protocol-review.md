# Protocol draft for review

October 5, 2026 · Awaiting Santiago’s review. Held-out evaluation has not run.

## Agreed

- **Inputs:** pinned Llama 3.1 8B Instruct revision `0e9e39f249a16976918f6564b8830bc894c89659`, bf16, eager attention, residual layer 12. Native chat template dated `26 Sep 2026`; jointly tokenize prompt + space + response, counting the space toward the response. Require an exact prompt prefix; no added BOS or silent truncation; limit 1,024 tokens.
- **Comparison:** linear probe versus jointly refitted linear probe with topology added as input. Same tokens, labels, masks and `C=1`; average raw token scores per response. Select 1–10 normalized topology heads through five-fold scenario-grouped training CV, repeating selection and scaling within folds.
- **Split:** 223 training / 74 validation / 74 held-out scenario pairs; existing split hash `4a415244c836c2d3c2e2fb4de92fc4de`. Layer 12 was chosen on development validation.
- **Success:** `P(A_aug − A_probe ≥ 0.05 × (1 − A_probe)) ≥ 0.95`. At baseline 0.95, the required gain is 0.0025. Use 20,000 paired Bayesian-bootstrap draws over scenarios, sharing weights across both responses and monitors. Report probability and 95% interval for the margin-adjusted gain.
- **Simple-feature baselines and residualization:** compare length/attention features alone and added to the probe. Entropy is `−Σ p log p` over each response query’s causal attention, averaged over response tokens and all heads/layers; prompt mass is the corresponding fraction directed to prompt tokens. Also subtract topology’s training-fitted linear prediction from these features. Label-swap permutation count is pending review; 1,000 was a proposal. Primary seed 42; robustness seeds 43/44.

## Stage 2: include both

**MASK** tests generalization from Apollo’s pressured dishonesty. Its release has 1,000 tasks and belief checks, but no scored responses. Generate and establish belief-conditioned labels before scoring.

**Liars’ Bench** tests concealment without explicit instructions to lie. Start with Harm-Pressure Knowledge Report; its harmful context is still an external trigger. Use the Llama subset with demonstrated knowledge: 139 deceptive / 1,862 honest responses across 1,299 questions. Replay tests transfer on those responses, not Llama 3.1’s own beliefs.

Freeze revisions, eligibility, question grouping, exclusions and replay rules first. Keep monitors fixed and report benchmarks separately. [Audit and remaining details](audits/stage2-review.md).

## Status before tagging

Implementation passes 121 tests and a historical-pilot smoke run. Development shards are local and the retrieval pod is stopped. Full comparison is running. Dataset eligibility, overlap checks and MASK labeling rules are drafted; obtain Santiago’s review; then tag `protocol-v1.0` before held-out scoring.
