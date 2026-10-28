#!/bin/bash
set -u
cd /workspace/topodeception/liars-full-20261027
export HF_HOME=/workspace/.cache/huggingface/whitespace-rerun HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
PY=/workspace/repos/topological-signatures-of-deception/.venv/bin/python
trap 's=$?; echo "$s" > worker.exit' EXIT
set -e
$PY -u run_full.py > generation.log 2>&1
$PY prepare_eval.py --pilot . --out detector-inputs --stage1-evidence stage1-evidence.json > preparation.log 2>&1
$PY -u score_eval.py --code /workspace/topodeception/nonreview-code-20261021 --inputs detector-inputs --monitors /workspace/topodeception/stage1-final-v1 --out detector-results --allow-provisional-judge-labels > scoring.log 2>&1
$PY summarize_eval.py --scores detector-results/scores.jsonl --complete detector-results/complete.json --out detector-results/auc-summary.json > auc.log 2>&1
