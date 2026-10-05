# Entry points. `make help` lists them.
.DEFAULT_GOAL := help
PY := .venv/bin/python
SPLIT := data/splits/stage1_v1.json
RESPONSES := data/processed/apollo.jsonl
ACTS := $(shell . ./.env 2>/dev/null; echo $${TOPODECEPTION_DATA_ROOT:-data}/activations)

.PHONY: help setup setup-cpu lock smoke test test-all lint fmt typecheck check audit prepare-apollo splits extract-pilot stage1 clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-16s %s\n", $$1, $$2}'

setup:  ## install EXACTLY the locked environment (uv.lock). This is what RunPod and CI run.
	uv sync --frozen --extra dev

setup-cpu:  ## laptop without a GPU: same lock; the PyPI torch wheel runs on CPU (larger download)
	uv sync --frozen --extra dev

lock:  ## re-resolve uv.lock after editing pyproject.toml; commit the result
	uv lock

smoke:  ## six required checks, ending with Track A on real GPT-2 attention. Run this first.
	$(PY) scripts/00_smoke_test.py

test:  ## unit tests (fast, no model downloads)
	$(PY) -m pytest -q -m "not slow"

test-all:  ## also the slow tests (real tokenizer and loader on gpt2)
	$(PY) -m pytest -q

lint:  ## ruff
	$(PY) -m ruff check src tests scripts

fmt:  ## ruff format and import sort
	$(PY) -m ruff format src tests scripts && $(PY) -m ruff check --fix src tests scripts

typecheck:  ## mypy on the package
	$(PY) -m mypy src/topodeception

check: lint test  ## what CI runs; run it before every pull request

audit:  ## week 1 model compatibility audit. MODEL=... make audit
	$(PY) scripts/01_model_audit.py --model $(MODEL) --dtype bfloat16

prepare-apollo:  ## normalize pinned Apollo pairs and build the scenario-grouped split. APOLLO_ROOT=...
	$(PY) scripts/prepare_apollo_paired.py --apollo-root $(APOLLO_ROOT) --responses $(RESPONSES)
	$(PY) scripts/02_build_splits.py --responses $(RESPONSES) --out $(SPLIT) --group-metadata-key scenario_id

splits:  ## build and commit the one prompt-disjoint partition
	$(PY) scripts/02_build_splits.py --responses $(RESPONSES) --out $(SPLIT)

extract-pilot:  ## 100-response extraction. Always run this before a full one. MODEL=... LAYERS="12 16 20"
	$(PY) scripts/03_extract.py --responses $(RESPONSES) --split $(SPLIT) \
		--model $(MODEL) --layers $(LAYERS) --out $(ACTS) --limit 100

stage1:  ## frozen final comparison; set DEV_ACTS, HELDOUT_ACTS and PROTOCOL_TAG
	$(PY) scripts/04_stage1_eval.py --development-activations $(DEV_ACTS) \
		--heldout-activations $(HELDOUT_ACTS) --responses $(RESPONSES) \
		--split $(SPLIT) --protocol-tag $(PROTOCOL_TAG)

clean:  ## remove caches, never data or runs
	rm -rf .pytest_cache .ruff_cache .mypy_cache **/__pycache__

verify-splits:  ## regenerate the primary split in memory and verify its SHA-256
	$(PY) scripts/16_verify_stage1_split.py --responses $(RESPONSES) --split $(SPLIT)

apollo-handoff:  ## pinned dataset adapters, exclusions and separate grouped splits
	$(PY) scripts/15_prepare_apollo_handoff.py --apollo-root $(APOLLO_ROOT) --out $(HANDOFF_OUT)
