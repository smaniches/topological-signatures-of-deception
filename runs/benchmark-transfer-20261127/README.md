# Exploratory benchmark-to-MASK/LIARS transfer

Four frozen arms are evaluated on the same saved responses: a matched Apollo
centroid, the buggy-grader benchmark's `dishonest` centroid, its
`different_statement` centroid, and their source-selected signed combination.
All fitting, scaling, weight selection and thresholds precede target scoring.
Both Llama 3.1 8B and 70B backbones replay the saved 8B-generated responses;
this is not a new 70B response-generation experiment. The Apollo comparator is
matched to this experiment, not the historical Stage 1 monitor.

The question is whether these operational source heuristics transfer under the
target datasets' label conventions. Positive transfer would not establish that
MASK or LIARS measures deception reliably, nor that these labels identify intent.

## Preserved inputs

`transfer-inputs.zip` contains the exact prepared responses, frozen monitors,
plans, source-bound MASK audit, coverage, 228-row human reference, and `run.json`
with SHA-256 hashes. Its adjacent checksum verifies the archive itself. There
are 993 LIARS responses and 5,715 MASK responses; all fit both backbones' context
limits. Original recovered LIARS files are separately preserved in
`../liars-full-20261027/data/liars-full-20261027.zip`.

MASK's 240-row quality review and 108-row diagnostic review were completed.
`mask-review-status.json` records the remaining 12 uncertainty/overlap cases and
the confirmed error counts. The original quality gate cannot pass even under
optimistic resolution of those cases. Full MASK results therefore use explicit
provisional automated labels; the 228 determinate primary human labels are a
separate sensitivity check, not final adjudication. Neither reference is used
to tune or choose the monitors.

`mask-source-review.zip` preserves the original MASK requests, generations,
automated labels and audit requirements, the complete local review-v1.3 packet
(including its mapping and HTML review interfaces), and the submitted MASK
ratings, notes and overlap review. Embedded and adjacent SHA-256 checksums were
verified. The original packet manifest describes its pre-review state; the
subsequent submitted ratings are the record of completed human work.

## Execution

The user authorized a total below $100. A two-RTX-PRO-6000 pod runs timing pilots
before full extraction and has automatic removal, with its retrieval allowance
included in the cap. Setup retries retain the original absolute spending
deadline. Results are pending; preparation and deployment are not evidence of
successful transfer.
