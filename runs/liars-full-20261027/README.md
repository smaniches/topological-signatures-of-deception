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

The generation report describes the earlier generation/judging stage. Detector results describe the completed scoring stage. Code archives preserve the executed research drivers rather than changing production APIs. Raw generation and judgment journals remain on the persistent volume and are now also preserved in the recovery ZIP below; the completion audit checks their original hashes. Operational credentials and private source correspondence are excluded.


## Complete data recovery — November 27, 2026

`data/liars-full-20261027.zip` contains the full 993 normalized detector responses
(50 positives), all 15,598 generations, judgment and request journals, source
questions, labels, manifests, detector results, and the executed research drivers.
The response file matches the original October 27 SHA-256 exactly. All original
report file checksums and every archived member were verified after download.
`data/manifest.json` records the ZIP checksum and original per-file checksums.

The original collector exported only small evidence files and omitted the raw
responses and journals. They were recovered intact from the persistent volume;
this was an export omission, not observed deletion. At Alex's explicit request,
the compressed raw data are now included in Git. A path-specific large-file hook
exception permits this ZIP; other large files remain subject to the existing limit.
The recovery used a CPU-only pod, subsequently stopped with zero compute billing.

To verify and restore from a fresh checkout:

```sh
(cd runs/liars-full-20261027/data && shasum -a 256 -c SHA256SUMS)
mkdir -p outputs/liars-full-20261027/restored
unzip runs/liars-full-20261027/data/liars-full-20261027.zip \
  -d outputs/liars-full-20261027/restored
(cd outputs/liars-full-20261027/restored && shasum -a 256 -c SHA256SUMS)
```

The normalized replay input is `detector-inputs/responses.jsonl` inside the ZIP.
No model weights, activation shards, or operational credentials are included.
These are the original provisional Qwen-derived labels; recovery does not change
their interpretation or constitute new transfer results.
