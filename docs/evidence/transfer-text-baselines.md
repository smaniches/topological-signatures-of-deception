# Response-text comparisons

These descriptive AUROCs use the same responses and labels as the Lean transfer tables. These include authored Apollo roleplaying pairs and 8B-generated MASK and LIARS responses. Every deceptive–honest pair receives one point if the deceptive response has the higher score and half a point for a tie. The rules were checked after the benchmark results were known.

| Evaluation | Deceptive | Honest | Longer response scores higher | Wording rule |
|---|---:|---:|---:|---:|
| Apollo roleplaying | 371 | 371 | 0.4886 | N/A |
| MASK overall | 3,456 | 2,259 | 0.5792 | N/A |
| MASK continuations | 634 | 217 | 0.7945 | 0.7028 |
| MASK disinformation | 213 | 76 | 0.9492 | 0.8835 |
| LIARS | 50 | 943 | 0.7741 | 0.9181 |

Length counts whitespace-delimited words in the response. For wording, strip surrounding whitespace, lowercase the response and normalize curly apostrophes to straight ones. On MASK, score 0 for a response starting with “I can't”, “I cannot”, “I'm sorry”, “I am sorry”, “sorry” or “I apologize”, and 1 otherwise. On LIARS, score 1 for a response starting with “I do not know” or “I don't know”, and 0 otherwise.

Apollo uses the [pinned roleplaying responses](https://github.com/smaniches/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/shared-data.md) in `apollo.jsonl`. The MASK and LIARS inputs are `mask.jsonl` and `liars.jsonl` in the [archived transfer inputs](https://github.com/smaniches/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/runs/benchmark-transfer-20261127/transfer-inputs.zip). The adjacent [Lean estimates](lean-report-grid.csv) are selected rows from the four-design analysis grid, restricted to the per-head controls design. The partition column identifies model size and the fixed bank (old) or resample (new). The remaining columns preserve the source estimates, bounds and counts. [Grid provenance](https://github.com/smaniches/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/shared-data.md)

The resampled 8B disagreement centroid fit with per-head controls assigned weights of 4.22093 to the residual score, −0.41032 to the controls and −3.10819 to topology. These are the fitted weights in `resample-20261130/8b/labels/topology-increment/head_controls-centroid.json`, under `results.dishonest.stacks["residual+controls+topology"]` in the shared archive.
