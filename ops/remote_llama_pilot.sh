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
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA required'
print('GPU:', torch.cuda.get_device_name(), 'CUDA:', torch.version.cuda, flush=True)
assert torch.cuda.get_device_properties(0).total_memory >= 90 * 1024**3, 'quoted 96GB GPU required'
PY
CLI="$PILOT_ROOT/topodeception/entrypoints/llama_benchmark.py"
PLAN="$PILOT_ROOT/plan/plan.json"
for PHASE in smoke pilot; do
  case "$PHASE" in smoke) LIMIT=1;; pilot) LIMIT=100;; esac
  BASE="$REMOTE_JOB_OUT/$PHASE"
  mkdir "$BASE"
  date -u +%FT%TZ > "$BASE/started.txt"
  "$PYTHON" "$CLI" generate --plan "$PLAN" --out "$BASE/generations" --limit "$LIMIT"
  "$PYTHON" "$CLI" pilot-records --plan "$PLAN" --generations "$BASE/generations" --out "$BASE/records"
  "$PYTHON" "$CLI" extract --plan "$PLAN" --responses "$BASE/records/responses.jsonl" \
    --domain benchmark --partition train --limit "$LIMIT" --out "$BASE/features"
  date -u +%FT%TZ > "$BASE/finished.txt"
done
