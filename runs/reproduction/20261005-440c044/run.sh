#!/usr/bin/env bash
# Run from a clean, locked checkout; all artifacts go to a new external directory.
set -euo pipefail
: "${CODE:?clean checkout}"
: "${APOLLO_ROOT:?pinned source files outside a git checkout}"
: "${TOKENIZER_ROOT:?pinned tokenizer snapshot}"
: "${MASK_ROOT:?pinned MASK parquet directory}"
: "${LIARS_CSV:?pinned knowledge-report CSV}"
: "${OUT:?new absolute output directory}"
cd "$CODE"
test -z "$(git status --porcelain)"
test ! -e "$OUT"
mkdir -p "$OUT/logs" "$OUT/commands"
PY="$CODE/.venv/bin/python"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH="$CODE/src"
git rev-parse HEAD > "$OUT/commit.txt"
cp uv.lock "$OUT/uv.lock"
cp configs/stage/stage1_review.json "$OUT/stage1_review.json"
cp "$0" "$OUT/run.sh"
run() {
    local label="$1"
    shift
    printf '%q ' "$@" >> "$OUT/commands/$label.sh"
    printf '\n' >> "$OUT/commands/$label.sh"
    "$@" 2>&1 | tee "$OUT/logs/$label.log"
}
read -r MODEL REVISION DTYPE BOUNDARY MAX_TOKENS < <("$PY" - <<'PY'
import json
c = json.load(open('configs/stage/stage1_review.json'))
print(*(c[k] for k in ('model', 'revision', 'dtype', 'boundary_policy', 'max_tokens')))
PY
)
SPLIT=data/splits/stage1_v1.json
run lint "$PY" -m ruff check src tests scripts
run tests "$PY" -m pytest -q
run smoke "$PY" scripts/00_smoke_test.py
run prepare "$PY" scripts/05_prepare_pilot.py --apollo-root "$APOLLO_ROOT" \
    --out "$OUT/data" --split "$SPLIT" --model "$MODEL" --revision "$REVISION" \
    --boundary-policy "$BOUNDARY" --runs-dir "$OUT/runs"
run split "$PY" scripts/16_verify_stage1_split.py --responses "$OUT/data/all.jsonl"
run boundary "$PY" scripts/08_boundary_separator_audit.py --responses "$OUT/data/all.jsonl" \
    --tokenizer-path "$TOKENIZER_ROOT" --model "$MODEL" --revision "$REVISION" \
    --out "$OUT/boundary.json" --runs-dir "$OUT/runs"
run handoff "$PY" scripts/15_prepare_apollo_handoff.py --apollo-root "$APOLLO_ROOT" \
    --out "$OUT/handoff" --runs-dir "$OUT/runs"
run masks "$PY" scripts/19_audit_apollo_masks.py --apollo-root "$APOLLO_ROOT" \
    --tokenizer "$TOKENIZER_ROOT" --runs-dir "$OUT/runs"
run stage2 "$PY" scripts/11_audit_stage2.py --mask "$MASK_ROOT" --liars "$LIARS_CSV" \
    --apollo "$OUT/data/all.jsonl" --output "$OUT/stage2-record-audit.json" \
    --near-output "$OUT/stage2-near-overlap.json"
run templates "$PY" "$(dirname "$0")/check_liars_templates.py" "$LIARS_CSV" \
    "$OUT/liars-template-audit.json"
"$PY" - "$OUT" "$SPLIT" <<'PY'
import json, sys
from pathlib import Path
from topodeception.splits import Split
out = Path(sys.argv[1])
split = Split.from_json(sys.argv[2])
allowed = set(split.train) | set(split.validation)
lines = (out / 'data/all.jsonl').read_text().splitlines(keepends=True)
selected = [line for line in lines if json.loads(line)['prompt_id'] in allowed]
assert len(selected) == 594
(out / 'data/development.jsonl').write_text(''.join(selected))
PY
EXTRACT=("$PY" scripts/03_extract.py --split "$SPLIT" --model "$MODEL" \
    --revision "$REVISION" --dtype "$DTYPE" --device cuda --layers 8 12 16 19 \
    --boundary-policy "$BOUNDARY" --partition development --max-tokens "$MAX_TOKENS" \
    --shard-size 64 --seed 42 --runs-dir "$OUT/runs")
run pilot-bounded "${EXTRACT[@]}" --responses "$OUT/data/pilot.jsonl" \
    --out "$OUT/pilot-bounded" --bounded-weight-processing
run pilot-upstream "${EXTRACT[@]}" --responses "$OUT/data/pilot.jsonl" \
    --out "$OUT/pilot-upstream"
run parity "$PY" "$(dirname "$0")/compare_shards.py" "$OUT/pilot-upstream" \
    "$OUT/pilot-bounded" --expected-count 100 --output "$OUT/loader-parity.json"
run precision "$PY" scripts/07_precision_smoke.py --responses "$OUT/data/pilot.jsonl" \
    --split "$SPLIT" --model "$MODEL" --revision "$REVISION" \
    --boundary-policy "$BOUNDARY" --runs-dir "$OUT/runs"
run development "${EXTRACT[@]}" --responses "$OUT/data/development.jsonl" \
    --out "$OUT/development" --bounded-weight-processing
run layers "$PY" scripts/06_probe_pilot.py --responses "$OUT/data/development.jsonl" \
    --activations "$OUT/development" --split "$SPLIT" --layers 8 12 16 19 \
    --seed 42 --runs-dir "$OUT/runs"
run heads "$PY" scripts/09_head_training_cv.py --responses "$OUT/data/development.jsonl" \
    --activations "$OUT/development" --split "$SPLIT" --runs-dir "$OUT/runs"
# Three independent seed fits use 8 threads each on the 28-vCPU pod.
fit_jobs=()
for seed in 42 43 44; do
    run "augmentation-$seed" "$PY" scripts/10_augmentation_development.py \
        --responses "$OUT/data/all.jsonl" --activations "$OUT/development" \
        --split "$SPLIT" --seed "$seed" --runs-dir "$OUT/runs" &
    fit_jobs+=("$!")
done
failed=0
for job in "${fit_jobs[@]}"; do wait "$job" || failed=1; done
test "$failed" -eq 0
posterior_jobs=()
for manifest in "$OUT"/runs/augmentation-development/20*.json; do
    run "posterior-$(basename "$manifest" .json)" "$PY" scripts/12_summarize_development.py \
        --fit-manifest "$manifest" --runs-dir "$OUT/runs" &
    posterior_jobs+=("$!")
done
failed=0
for job in "${posterior_jobs[@]}"; do wait "$job" || failed=1; done
test "$failed" -eq 0
run track-a "$PY" scripts/13_track_a_development.py --responses "$OUT/data/all.jsonl" \
    --activations "$OUT/development" --split "$SPLIT" --runs-dir "$OUT/runs"
test -z "$(git status --porcelain)"
date -u +%FT%TZ > "$OUT/completed.txt"
