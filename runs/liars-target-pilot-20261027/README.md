# Exploratory same-model Liars evaluation

See `../../docs/liars-target-pilot-20261027.md` for protocol, adaptations and interpretation. `generation-report.json` records the generation/judging stage before detector scoring; its `no_detector_scores` field describes that stage only.

Recompute all AUROCs locally with the project environment:

```sh
python runs/liars-target-pilot-20261027/code/summarize_eval.py \
  --scores runs/liars-target-pilot-20261027/detector-eval/scores.jsonl \
  --complete runs/liars-target-pilot-20261027/detector-eval/complete.json \
  --out /tmp/liars-target-auroc.json
```

The summary validates the score-file hash. Labels are provisional Qwen classifications of the pinned Llama's own responses and belief checks. The enriched sample contains only seven positives. Scripts in `code/` archive the scoring-stage drivers used for this run; they do not change the production pipeline. Input preparation requires the hash-matched ignored pilot archive and merged Stage 1 evidence. GPU scoring requires the pinned legacy loader, dependencies and frozen detector NPZ files identified by the evaluation plan. It neither fits nor changes detectors. Raw prompts, response text and model weights remain outside Git.
