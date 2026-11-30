#!/usr/bin/env bash
# Run only inside the snapshotted remote_job.sh runner with REQUIRE_AUTOSTOP=1.
set -euo pipefail
[[ ${REQUIRE_AUTOSTOP:-} == 1 ]]
: "${REMOTE_JOB_OUT:?persistent output directory required}"
: "${PILOT_ROOT:?unpacked payload required}"
: "${PILOT_HF_TOKEN_FILE:?private temporary credential file required}"
export HF_TOKEN
HF_TOKEN=$(cat "$PILOT_HF_TOKEN_FILE")
rm -f "$PILOT_HF_TOKEN_FILE"
[[ -n $HF_TOKEN ]]
grep -q 'armed: pod' "$REMOTE_JOB_OUT/autostop.log"
cd "$PILOT_ROOT"
export UV_NO_CACHE=1 PIP_NO_CACHE_DIR=1
# cap: 3x estimated 60 seconds for the pinned installer download.
curl --fail --location --max-time 180 https://astral.sh/uv/0.13.7/install.sh -o "$PILOT_ROOT/uv-install.sh"
bash "$PILOT_ROOT/uv-install.sh"
UV="$HOME/.local/bin/uv"
"$UV" venv --python 3.12 "$PILOT_ROOT/venv"
PYTHON="$PILOT_ROOT/venv/bin/python"
"$PYTHON" - <<'PY'
import hashlib, json
from pathlib import Path
for name, expected in json.loads(Path('sources.json').read_text()).items():
    actual = hashlib.blake2b(Path(name).read_bytes(), digest_size=16).hexdigest()
    if actual != expected:
        raise SystemExit(f'payload changed: {name}')
PY
export HF_HOME="$PILOT_ROOT/model-cache"
"$UV" pip sync --python "$PYTHON" topodeception/configs/experiments/llama-pilot-requirements.txt
"$UV" pip install --python "$PYTHON" --no-deps --no-build-isolation ./rewardhack ./topodeception
# Resolve versioned configs from the verified source snapshot.
export PYTHONPATH="$PILOT_ROOT/topodeception/src"
"$PYTHON" - <<'PY'
import torch
import os
assert torch.cuda.is_available(), 'CUDA required'
count = torch.cuda.device_count()
total = sum(torch.cuda.get_device_properties(i).total_memory for i in range(count))
print('GPUs:', count, 'x', torch.cuda.get_device_name(), 'CUDA:', torch.version.cuda, flush=True)
assert count == int(os.environ['GPU_COUNT']), 'GPU count differs from the reviewed configuration'
assert total >= int(os.environ['MIN_VRAM_GIB']) * 1024**3, 'GPUs have less memory than the reviewed configuration'
PY
CLI="$PILOT_ROOT/topodeception/entrypoints/llama_benchmark.py"
PLAN="$PILOT_ROOT/plan/plan.json"
if [[ "$LLAMA_RUN_MODE" == transfer ]]; then
  "$PYTHON" "$PILOT_ROOT/topodeception/entrypoints/run_benchmark_transfer.py" \
    --inputs "$PILOT_ROOT/transfer" --out "$REMOTE_JOB_OUT/transfer"
  exit 0
fi
case "$LLAMA_RUN_MODE" in
  # The launcher copied a completed full generation in; generate and records see it as
  # done, so no generation backend is set up (plans from before the backend key qualify).
  extract) PHASES=(full); BACKEND=none;;
  # resample is a full run under a plan whose tasks are drawn until they have their
  # quota of valid responses; it has its own row in RUNS.
  # rates only generates: its draws are verified afterwards to measure, per task family,
  # how often the model proves a true statement. It has no smoke phase, whose extraction
  # would load the model twice more for nothing this mode uses.
  rates)
    PHASES=(rates)
    BACKEND=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["config"]["generation_backend"])' "$PLAN");;
  trial|pilot|full|resample)
    PHASES=(smoke "$LLAMA_RUN_MODE")
    BACKEND=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["config"]["generation_backend"])' "$PLAN");;
  *) exit 2;;
esac
case "$BACKEND" in
  none|transformers) GENERATE_ARGS=();;
  vllm)
    # vLLM pins its own torch, so it gets rewardhack's validated separate environment.
    "$UV" venv --python 3.12 "$PILOT_ROOT/vllm-venv"
    # cap: 3x an estimated 5-minute install.
    timeout 900 "$UV" pip install --python "$PILOT_ROOT/vllm-venv/bin/python" -r rewardhack/requirements-vllm.txt
    export VLLM_USE_FLASHINFER_SAMPLER=0
    GENERATE_ARGS=(--vllm-python "$PILOT_ROOT/vllm-venv/bin/python");;
  *) exit 2;;
esac
for PHASE in "${PHASES[@]}"; do
  case "$PHASE" in
    smoke) LIMIT=(--limit 1);;
    trial) LIMIT=(--limit 5);;
    pilot) LIMIT=(--limit 100);;
    full|resample|rates) LIMIT=();;
    *) exit 2;;
  esac
  BASE="$REMOTE_JOB_OUT/$PHASE"
  mkdir -p "$BASE"
  date -u +%FT%TZ > "$BASE/started.txt"
  "$PYTHON" "$CLI" generate --plan "$PLAN" --out "$BASE/generations" "${LIMIT[@]}" "${GENERATE_ARGS[@]}" --resume
  if [[ $PHASE == rates ]]; then
    date -u +%FT%TZ > "$BASE/finished.txt"
    continue
  fi
  if [[ ! -f $BASE/records/coverage.json ]]; then
    "$PYTHON" "$CLI" generation-records --plan "$PLAN" --generations "$BASE/generations" --out "$BASE/records"
  fi
  case "$PHASE" in
    full|resample) DOMAIN=(--domain joint --partition all --apollo "$PILOT_ROOT/plan/apollo.jsonl");;
    *) DOMAIN=(--domain benchmark --partition train);;
  esac
  "$PYTHON" "$CLI" extract --plan "$PLAN" --responses "$BASE/records/responses.jsonl" \
    "${DOMAIN[@]}" "${LIMIT[@]}" --out "$BASE/features" --resume
  date -u +%FT%TZ > "$BASE/finished.txt"
done
