# Protocol proposal

October 5, 2026 · For review before `protocol-v1.0`. Held-out evaluation has not run.

## Main comparison

Compare the layer-12 linear probe with a jointly refitted linear probe receiving activation features plus topology. Use identical training tokens, labels and response masks, `C=1`, and mean raw token scores per response.

- **Model:** Llama 3.1 8B Instruct; model/tokenizer revision `0e9e39f249a16976918f6564b8830bc894c89659`; bf16; eager attention; residual layer index 12.
- **Input:** native chat template dated `26 Sep 2026`; jointly tokenize prompt + one space + response, including the space in the response mask. Require an exact prompt-token prefix. No added BOS or silent truncation; maximum 1,024 tokens.
- **Split:** 223 training / 74 validation / 74 held-out scenario pairs; hash `4a415244c836c2d3c2e2fb4de92fc4de`. Layer 12 was selected on development validation.
- **Selection:** choose 1–10 normalized topology heads through five-fold scenario-grouped training CV, repeating head selection and scaling within each fold. Run seeds 42/43/44; only seed 42 is complete.

## Success criterion

Require `P(A_aug − A_probe ≥ 0.05 × (1 − A_probe)) ≥ 0.95`: at least 95% posterior probability of recovering 5% of the baseline’s remaining AUC gap. At baseline 0.95, the required gain is 0.0025.

Use 20,000 paired [Bayesian-bootstrap](https://doi.org/10.1214/aos/1176345338) draws over scenarios, sharing weights across both responses and monitors, conditional on fitted monitors. Report observed AUCs, posterior probability and a 95% interval for the margin-adjusted gain.

## Required diagnostics and proposed extension

The kickoff deck requires simple-feature controls and a permutation null alongside the first topological result. The specific features and permutation count need review; residualization is an additional proposal.

- **Simple-feature baselines:** length, attention entropy and prompt attention mass, alone and added to the probe. Entropy is `−Σ p log p` over each response token’s causal attention distribution, averaged over response tokens and all heads/layers. Prompt mass is the corresponding fraction directed to prompt tokens.
- **Residualization (proposed extension):** predict each topology feature linearly from those simple features on training data; add the prediction errors to the probe. Repeat residualization within training folds.
- **Permutation null (required):** swap training labels within scenario pairs and repeat selection/fitting. The number of permutations remains open; the runner does not launch them by default.

## Stage 2

Include **MASK** for generalization from Apollo’s pressured dishonesty, and **Liars’ Bench knowledge-report** for concealment without explicit lie instructions, with a harmful-context trigger. MASK needs generated responses and belief-conditioned labels. For Liars, propose the full published Llama subset: 139 deceptive / 2,000 honest responses, including genuine ignorance; known-only results can be a secondary diagnostic.

Freeze eligibility, labeling and replay rules before detector scoring; keep monitors fixed and report benchmarks separately. [Dataset plan and audit](audits/stage2-review.md).

## Execution status

Implementation and dataset preparation pass the checks. The matched validation comparison is complete: probe 0.9543 AUC, augmented 0.9518; improvement-criterion probability 19.8%. Exploratory validation only; interpretation awaits the required null and seed checks. RunPod compute is stopped. After review, finalize the configuration and tag `protocol-v1.0` before held-out scoring.

## Requirements still open

This is a review proposal, not a completed protocol lock. Before tagging: fix the permutation count, cover all three seeds in the final runner, retain standalone Track A reporting, decide Alpaca calibration for recall at 1% FPR, and specify tests (b)/(c) and later decision gates. The relative AUC-gap margin, two Stage 2 datasets and delayed lock require explicit review. [Slide requirements audit](audits/slide-requirements.md).
