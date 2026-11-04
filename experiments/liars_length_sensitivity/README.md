# Liars response-length sensitivity, November 4, 2026

**Status: POST_HOC_EXPLORATORY.** This is a bounded, reproducible analysis of already-frozen detector scores, not a new SPAR hypothesis, model run, protocol amendment, independently judged label set, or ongoing workstream. The original data, evaluation protocol and historical outcomes are unchanged.

## Input and provenance

- Frozen per-response score archive: `runs/liars-full-20261027/detector-results/scores.jsonl.gz`
- Original reported scores: `runs/liars-full-20261027/detector-results/auc-summary.json`
- Expected SHA-256 of **decompressed** JSONL: `bacf3391ca01c605854d51642f6ddd76f1546913dae2a13643e17b0a24be859b`
- Git blob SHA-1 of the gzip archive: `9ac9029e301f12a0afadaefea74631c25b4f2a0a`
- `results-20261104.json` preserves the separately executed JavaScript pairwise calculation from this research session. It is not misrepresented as output produced by the Python CLI.

## Observations (original detector score direction, seed 42)

| Comparison | Linear probe | Probe + topology |
| --- | ---: | ---: |
| Pooled AUROC, all eligible responses | 0.23761749 | 0.24745355 |
| Pairwise concordance, **exact same response-token count** | 0.33143857 | 0.34426468 |

The exact-length comparison contains 6,861 positive-negative pairs and gives each of 48 of the 50 positive responses at least one length match. Pairs are dependent and can span different questions. The conditional concordance is **not** an unbiased estimate of population AUROC. The reduced reversal in this restricted comparison is consistent with response-length effects, but does not identify causality or demonstrate generalization. Labels remain provisional and model judged.

The reported numerical results were computed from the actual 993-row archive (965 scored; 50 positives, 915 negatives). An independent pair-ranking calculation matched all 15 frozen AUROCs to within `1.11e-16`. The archive's gzip CRC32 was verified. No new model inference, activations, training or GPU spending occurred.

## Run from repository root

```sh
python3 -m unittest discover -s experiments/liars_length_sensitivity -p 'test_*.py'
python3 experiments/liars_length_sensitivity/analysis.py \
  --scores runs/liars-full-20261027/detector-results/scores.jsonl.gz \
  --official runs/liars-full-20261027/detector-results/auc-summary.json \
  --out /tmp/spar-liars-length-recomputed.json
```

The Python implementation passed deterministic unit tests and was syntax-checked before its GitHub commit. **It has not yet been rerun against the full private frozen archive.** Treat the standalone saved numerical results as the JavaScript computation and the Python module as a reproducibility implementation, not as independently confirmed parity until that command succeeds.

This analysis stands alone. No issue, assignment, branch of research, new acceptance threshold or collaboration obligation is introduced.
