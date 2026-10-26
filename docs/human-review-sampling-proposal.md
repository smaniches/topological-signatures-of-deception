# Human review scope v1.3 — October 26, 2026

Alex requested the full primary frame in response to Santiago's PR review.
This replaces the v1.2 recommendation to sample 44 of 74 scenarios. Do not
rewrite the v1.2 packet, its manifest, existing ratings or historical results.
Use the additive v1.3 revision; no human ratings or detector outcomes were
used to choose the newly included cases.

## Small frames: review the full frame

Review all 74 seed-42 scenarios, both honest/deceptive roles and all three
conditions: 74 × 2 × 3 = 444 responses. This is a census of the fixed generated
primary benchmark. There is no reason to sample a 74-scenario frame down to 44.
Absolute successes, denominators, rates, complete-scenario counts and paired
scenario posterior intervals are reported for original, control and attack.
Equally poor conditions must not be described as useful merely because their
relative rates are similar.

With complete behavior ratings, the original paired scenario Dirichlet gates
apply to behavior, attack success and relative detector resistance. The earlier
44-of-74 hypergeometric gate remains only a legacy calculation, not the current
analysis route. A census eliminates review-sampling uncertainty for this fixed
frame; it does not eliminate uncertainty about new prompts, generations or
models. Seed 43/44 behavior remains supplementary; no all-seed preservation
claim is implied by reviewing seed 42 alone.

Also review all 58 responses in the numeric-response uncertainty category,
rather than choosing ten. The other five unresolved categories each have more
than 100 responses; their existing ten-task diagnostic selections remain fixed.
This gives 108 unresolved diagnostic cases. These enriched diagnostics do not
estimate overall accuracy and must not relabel all 4,285 unresolved cases by
extrapolation. Future diagnostic packet preparation uses a census whenever a
category contains fewer than 100 responses.

## Large frames: retain the existing quality sample

The primary judge's resolved pools contain 3,456 deceptive and 2,259 honest
labels. Keep the already frozen 120 per class (240 total); these populations
are not small frames. One-sided exact binomial upper error bounds at alpha=.025
per class provide conservative simultaneous 95% coverage. At most one
adjudicated error per class clears the proposed 5% tolerance (upper 4.556%).
Report failures/inconclusive outcomes; do not redraw or repeatedly expand until
passing. The tolerance is an audit proposal, not proof that 5% label noise is
harmless to a small AUROC improvement.

Keep the same 30 independent second-reader overlaps from the larger review
frame, with a different human and adjudication of uncertainty/disagreement.
This is a rubric calibration check, not a precise reliability estimate or a
proposal to reduce a small primary population.

## Workload and migration

240 quality + 108 unresolved + 444 behavior = 792 primary review rows, plus
30 independent overlap ratings: 822 rating actions. Relative to v1.2, add 180
behavior responses and 48 diagnostics; retain every earlier review ID and row.
Export any existing ratings before switching pages. The new forms can import
old exports by ID while verifying immutable material and rejecting conflicts.
Unchanged quality/second-reader packets preserve their exact content hashes.

Script 53 verifies old hashes and adds cases from the same frozen generations;
script 49 validates completed ratings; script 50 requires v1.3 and performs
actual analysis only after human review. A merge does not approve results.
Santiago's methodological review remains open; no prior mentor approval is
implied. No regeneration, fitting, paid judging or detector scoring accompanied
this revision.
