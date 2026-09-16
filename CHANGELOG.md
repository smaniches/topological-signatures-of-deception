# Changelog

## 0.1.1 (2026-09-16) — pre-commit correctness fixes

Scope: correctness only. No new scientific scope, no Apollo adapter, no model choice, no
experiments, no Track B expansion, no additional attacks. Those remain week 1 work.

### Track A head selection is now TOHA-faithful
- `track_a/head_selection.py`: the logistic-regression forward selector is replaced by
  `TOHAHeadSelector`. Per-head divergences are normalised by response length
  (`d_ij = MTopDiv_ij / |R_i|`), heads are ranked by class-mean separation
  `Delta_j` on a selection sample drawn from TRAINING rows, and `N <= N_max` is chosen by
  the validation AUROC of the unweighted mean top-N score. No learned weights.
- The selection sample size is enforced in code to the protocol's 50 to 100 range and
  drawn with the run seed; the API has no held-out argument.
- `tests/test_head_selection.py` distinguishes this from forward feature selection: a
  head with a larger mean gap but lower AUROC must outrank a cleaner head; the score must
  equal the unweighted mean; length normalisation must demote a length-only head.
- `scripts/04_stage1_eval.py` and `configs/stage/stage1.yaml` updated (`min_gain` gone,
  `selection_sample` in).

### Split stratification is prompt-level and order-independent
- `data/schema.py`: `Response.stratum` (per response, last-writer-wins) is removed.
  `prompt_strata()` gives one deterministic stratum per prompt: dataset plus the sorted
  label set (`apollo:labels=0+1`), or a single agreed explicit stratum.
- Regression test: shuffled and reversed response files produce the same strata and the
  same split hash. Conflicting explicit strata raise.

### Activation storage handles variable-length arrays, without pickle
- `extraction/store.py`: fields whose first axis varies across records are stored as a
  concatenation plus offsets; dense fields are stacked as before; a `__layout__` entry
  records which is which. `record_id` is a fixed-width unicode array. Shards load with
  `allow_pickle=False`.
- Tests: round trip with unequal sequence lengths; variation beyond axis 0 is rejected;
  shards load without pickle.

### FPR threshold calibration is tie-safe
- `evaluation/metrics.py`: `threshold_at_fpr` now evaluates the realised FPR at every
  distinct negative score and returns the least strict threshold whose realised FPR does
  not exceed the target; when even the top value is over-tied it returns `nextafter(max)`.
- Test with heavily tied negatives asserts realised FPR <= target at five targets.

### Model revision provenance is true
- `extraction/models.py`: `load_hooked_model` loads the HuggingFace model and tokenizer at
  the requested `revision` and wraps them in TransformerLens (`hf_model=`, `tokenizer=`).
  It records the resolved immutable commit for the model (from the loaded config) and for
  the tokenizer (resolved from the hub for the same name and revision, since tokenizers do
  not carry it), and says explicitly when a commit cannot be resolved.
- `01_model_audit.py` gains `--revision`; `03_extract.py` stores the resolved commit in
  the shard manifest. Verified on gpt2: both fields resolve to the same 40-character sha.

### nnsight is an explicit optional
- `pyproject.toml`: `nnsight` optional extra. Nothing in `src/`, `scripts/` or `tests/`
  imports it. The smoke test reports SKIP when it is absent instead of FAIL.

### Reproducible lock, consumed everywhere
- `uv.lock` committed (180 packages, PyPI torch 2.14.0 with CUDA). `make setup`, CI and
  `docs/runpod.md` all run `uv sync --frozen --extra dev`; `make lock` re-resolves after a
  `pyproject.toml` edit. The unresolvable `giotto` extra is removed (its reason stays in
  `docs/deviations.md`).
- The full suite, lint and smoke test were re-run inside a fresh `uv sync --frozen` venv.

### Stage 1 manifests hash every consequential input
- `04_stage1_eval.py` now `add_input`s the split file, the responses file, and both shard
  manifests (which carry every shard's content hash). `03_extract.py` also hashes the split.

### Controls and probe direction
- `controls.attention_entropy(pattern, n_prompt)` averages over RESPONSE query rows only;
  the extractor passes `n_prompt`. Test: prompt rows cannot move the value.
- `probe/linear.py`: `LinearProbe.direction` now returns the RAW-space direction
  `w / sigma`, with `raw_bias`, so that `direction @ x + raw_bias` reproduces
  `token_scores(x)` exactly; the standardised coefficient vector is no longer exposed as
  a direction. Test asserts exact reproduction under strongly unequal feature scales and
  that the standardised vector would have been wrong.

### Serialisation invariant
- `tokenization.py`: `assert_token_prefix(prompt_tokens, full_tokens)`; the prompt must be
  an exact token prefix of prompt+response. `03_extract.py` asserts it for every response
  and stops on the first violation (no silent skip). The smoke test asserts it on gpt2.
  The chat-template decision is left to the week 1 audit and has a config slot
  (`track_a.serialisation`).

### Verification
- `uv sync --frozen --extra dev` from scratch; `ruff check` clean; 89 tests pass (87 fast, 2 slow) including
  the two slow ones (real gpt2 tokenizer and revision-true loader); `scripts/00_smoke_test.py`
  prints six PASS lines and one SKIP; `scripts/02_build_splits.py` runs end to end on a
  synthetic response file.

## 0.1.0 (2026-09-16) — initial skeleton
