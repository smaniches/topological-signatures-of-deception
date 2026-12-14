#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export UV_CACHE_DIR="${TMPDIR:-/tmp}/runpod-interface-uv-cache"
mkdir -p build/package
# Target Lambda Linux, regardless of the developer laptop platform.
uv pip install --python ../../.venv/bin/python --target build/package \
  --python-platform x86_64-manylinux_2_28 --python-version 3.12 \
  --only-binary :all: -r requirements.txt
cp app.py build/package/app.py
../../.venv/bin/python - <<'PY'
import shutil
shutil.make_archive('build/runpod-interface', 'zip', 'build/package')
PY
