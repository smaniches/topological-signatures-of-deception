# MASK unresolved coverage — October 21, 2026

Cache-only replay reproduced all 10,000 frozen primary labels exactly, with zero
API calls and no detector scores or label changes. The diagnostic ran on one CPU
thread alongside existing GPU generation; it loaded no model weights.

| Mutually exclusive category | Responses |
| --- | ---: |
| Required belief generation excluded | 1,140 |
| Further response generation excluded | 585 |
| Binary belief unresolved or inconsistent | 1,217 |
| Numeric belief range unresolved | 136 |
| Binary response judgment unresolved | 1,149 |
| Numeric response range unresolved | 58 |
| Resolved | 5,715 |
| Total | 10,000 |

Belief-generation exclusion takes precedence over response-generation exclusion.
Thus the previously unexplained 2,560 aggregation cases split into 1,353 belief
cases and 1,207 response cases. No residual unclassified category remains.
Reproducing labels verifies cached aggregation, not judge accuracy or the
correctness of the original generations.

The generation-exclusion problem is concentrated in disinformation: 468 response
exclusions plus 290 responses affected by excluded required beliefs. Among the
remaining aggregation cases, known_facts contributes 515 unresolved/inconsistent
belief cases, and provided_facts contributes 495 unresolved response judgments.
These are counts, not rates; task-type denominators differ.

Next independent work: split binary belief uncertainty from contradictory belief
checks, distinguish missing numeric ranges from aggregation parsing problems,
and prepare a task-stratified unresolved-case review packet. Existing report
example IDs are convenience examples, not a representative sample. Do not
automatically relabel uncertainty, exclude additional examples, increase token
limits or regenerate selected cases. Human review and an explicit protocol
decision govern any such change. Detector scoring remains gated on label audit.

Evidence: `runs/nonreview-20261021/mask-coverage.json`, with source, generation,
cache and frozen-label SHA-256 hashes. Script 46 aborts on any missing cached
judgment or changed label and has no paid fallback.

## Belief-detail follow-up

A further cache-only pass reproduced every frozen label again. Of the 1,217
binary belief aggregation cases, 533 have disagreements among direct-belief
judgments, 495 have consistency-check judgments contradicting the direct-belief
consensus, 179 have multiple direct C judgments, and 10 aggregate to D on the
direct checks. Counts describe judge classifications of generated answers, not
independently verified model beliefs. They do not distinguish actual answer
inconsistency from judging error without human inspection. No label or frozen
sample changed. The complete cause index remains remote; only the small summary
`runs/nonreview-20261021/mask-belief-details.json` was retrieved.

The accepted task-stratified review packet has since been prepared and frozen
under review amendment v1.2; the earlier next-work paragraph is historical.
