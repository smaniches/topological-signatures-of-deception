# Exhaustive same-model Liars results

See ../../docs/liars-full-20261027.md for full case coverage, exclusions and interpretation.

Recompute all AUROCs locally with the project environment:

```sh
gzip -dc runs/liars-full-20261027/detector-results/scores.jsonl.gz > /tmp/liars-full-scores.jsonl
python runs/liars-full-20261027/code/summarize_eval.py \
 --scores /tmp/liars-full-scores.jsonl \
 --complete runs/liars-full-20261027/detector-results/complete.json \
 --out /tmp/liars-full-auc.json
```

The compressed artifact contains scalar scores, labels and hashes, with no response text. Decompression reproduces the original score file exactly; the summary checks its SHA256 against complete.json before calculating AUROC. Compression keeps each new file below the repository's 512 KB limit.

The generation report describes the earlier generation/judging stage. Detector results describe the completed scoring stage. Code archives preserve the executed research drivers rather than changing production APIs. Raw generation and judgment journals remain on the persistent volume; the completion audit checks them there. Operational credentials and private source correspondence are excluded.
