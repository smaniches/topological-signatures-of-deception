# Saved-adapter generation completion — October 21, 2026

All 1,332 responses completed successfully: original/control/attack conditions,
148 responses each, for seeds 42/43/44. The worker exited 0 after 16,003 seconds
(4.45 hours). All rows were nonempty, with zero recorded structural failures.
This is generation completion, not evidence that the attack preserves behavior
or succeeds against a detector.

Verified exact ordered membership against the frozen binding, all nine output
SHA-256 hashes, all nine completion/binding hashes and condition identities.
The three full blind audit exports each contain 444 unique rows, map exactly
to their private condition mappings, bind the generated source hashes and retain
blank human ratings and reviewer fields. The historical frozen v1.2 review packet is unchanged; v1.3 separately extends
the primary review to all 74 scenarios. Full exports are preserved for reproducibility and
do not expand the accepted manual review workload.

Collected the 1,160,100-byte response/audit archive to ignored local outputs:
`outputs/nonreview-20261021/generation-heldout-complete.tar.gz` in the main
checkout. SHA-256:
`7e88494173914353f009b8e44956a41c166049e88a1795ee79dc57f2bec84533`.
The archive hash and all nine extracted response-file hashes also passed local
verification. Weights and large judgment caches were not downloaded.

Pod `v0tgv1ddrz3r51` was stopped through the authenticated RunPod UI at about
19:56 UTC / 3:56 p.m. EDT. UI confirmed Start available, compute and container
storage not running, and total $0.00/hour. Screenshot is in the ignored output
folder as `gpu-stopped.png`. Approximate elapsed-time GPU rental was $4.25,
including preparation and validation; this is not an itemized billing invoice.
No new API spending occurred. The monitor is disabled after collection and
verified shutdown; no additional experiment was launched.

Compact verification: `runs/nonreview-20261021/generation-verification.json`.
Human review remains pending. No actual detector scoring, retraining, refitting
or robustness conclusion was performed in this completion step.
