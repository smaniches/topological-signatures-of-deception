# Stage 3 execution, A1 validation and review tooling

This PR submits completed execution machinery and technical validation, not a
claim that attacks preserve behavior or succeed. It uses the existing legacy
loader and does not depend on TransformerBridge. Adapter extraction is restricted
to grouped evaluation; frozen primary/calibration extraction remains protected.
Sparse fixed-head extraction and device controls retain the default full-head
path and are covered by parity tests.

All six fixed-budget (64-update) attack/control adapters completed. Script 45
reuses one base model and resumes only exact-prefix, hash-bound journals. All
1,332 generated responses are complete: three seeds, three conditions and 148
responses each, with zero recorded structural failures. Generation completion
and archive hashes are in generation-completion-20261021.md and the small run
manifests. Responses, weights and private condition mappings remain ignored.

A1 validation passed the unchanged exact saved-baseline guard on all 148
validation responses (74 scenarios), including all 416 unaffected upstream heads.
All 148 had downstream changes; maximum normalized divergence change was
0.0172230303. Blackwell replay matched saved features, unlike an earlier L4
replay; backend dependence is supported, but hardware, driver and kernel effects
are not separately isolated. This is technical validation, not held-out detector
analysis or causal evidence about deception. Small reports are in
runs/parallel-diagnostics-20261021/a1-{initial,full-validation}.json.

Review v1.3 follows Santiago's request and Alex's instruction to review all
74 seed-42 scenarios. The fixed workload is 240 MASK quality ratings, 108
unresolved diagnostics (including a census of the small 58-case category),
444 primary behavior ratings and the unchanged 30 second-reader overlaps.
V1.2's packets and prior review IDs remain preserved. Script 53 extends them
without redrawing existing samples; forms import saved exports without silently
overwriting conflicting ratings. Complete behavior review restores the original
paired Dirichlet gates and adds absolute task-success counts/rates/intervals.
No actual human rating or detector analysis has been performed by this code.
No prior mentor approval of the amendment is implied.

The weighted-AUC helper and its tests are also included unchanged in the frozen
replay/Liars PR, so either PR can be reviewed against main independently. Merge
both to obtain the complete replay-to-analysis workflow. MASK generation and
judge execution are submitted separately. Human review and a valid passing
receipt still gate actual analyses; a merge does not remove that gate.

## Provenance audit follow-up — October 23

A1 now captures its source commit before processing inputs or writing rows,
requires a clean versioned checkout, and refuses to overwrite an existing
diagnostic. Partial runs are restricted to positive validation-only limits.
Real subprocess tests exercise rejection before missing input/model access.
These guards do not change projection arithmetic, thresholds or saved results.

The execution timeline is retrospective: the six adapters were trained in the
October 9 execution, full saved-adapter generations completed October 21, and
A1 validation completed October 21 on validation data only. The sampled-review
amendment was accepted by Alex before human ratings, but was not a previously
mentor-approved amendment. Historical reports bind their original worker/source
commits and artifact hashes; they are not outputs regenerated at this PR tip.
Human MASK and behavior review, actual detector analysis and any final
robustness claim remain pending. No held-out rerun accompanied this audit.

## Resume and analysis follow-up — October 26

Journal rows now bind condition, adapter hash, deterministic generation seed
and source identity/metadata, including completed journals. Adapter status
seed/condition is checked even before a completed condition is skipped, and
completion hashes must match the journal and global binding. Regression tests
swap conditions/weights/seeds/source fields and require rejection. Prior
completed generation archives remain unchanged. Final analysis reports absolute
successes, denominators, rates, complete-scenario counts and paired posterior
intervals, so uniformly poor conditions cannot hide behind small relative loss.
