# Frozen replay, calibration and independent Liars reconstruction

This PR supplies the execution/scoring commands behind the previously reported
Stage 1 calibration and Liars transfer results. It does not change the pinned
loader, monitor coefficients, score orientation, training selection or label
policy, and does not depend on TransformerBridge. Existing merged result notes
remain the source of the scientific conclusions.

Scripts 17/18 calibrate recall on separate controls and score frozen Apollo
replay; 21/22 score whole-response transfer and compare paired monitors under
scenario-grouped uncertainty. All five frozen monitor scores use aligned,
content-bound shards and explicit context exclusions. The 99th percentile
threshold uses strict greater-than detection. Plotters consume saved results;
none of these commands fits a new detector.

Script 44 independently reconstructs scores in NumPy from raw NPZ coefficients
and hashed feature shards, without importing the production scorer. All five
monitors match archived scores for all 2,047 retained Liars responses and seeds
42/43/44 (maximum absolute discrepancy below 1.3e-13). Pinned tokenizer checks
reproduce all 2,139 source windows, including 92 context-overflow exclusions.
Per-seed machine-readable reports are in runs/nonreview-20261021/.

Reconstruction preserves stored float32 topology normalization. Replacing it
with float64 changes primary-seed augmentation scores by up to 2.83e-6; this
is not an explanation of the below-chance polarity reversal. The audit does
not independently regenerate original activations, identify the reversal's
cause, or authorize evaluation-label-based score inversion. No new held-out
experiment or MASK detector analysis was run while preparing this PR.
