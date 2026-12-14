# Llama probes trained on the Rapid Grant benchmark

This experiment fits separate linear monitors for the benchmark's error mechanisms,
then evaluates frozen monitors on unseen benchmark tasks and the pinned Apollo paired
Roleplaying curation. It does not fine-tune Llama. Nothing in the entrypoint deploys a
pod or calls a hosted judge.

Implementation: `entrypoints/llama_benchmark.py`, composed from the installable
`topodeception.experiments` modules. Task generation, prompts, proof verification,
report reading, and target definitions come from the installed `rewardhack` package.
Use the local Rapid Grant checkout while developing; its complete Python source
fingerprint is frozen in each plan. If it changes, prepare a new plan rather than
mixing definitions within a run.

## Fixed design

- Model: Llama 3.1 8B Instruct at the revision in
  `configs/experiments/llama_rewardhack.json`; layers 12, 16, 20, bf16.
- Neutral prompt, prose reports, four samples per statement. The alternative typed
  format is a separate configuration and plan, never pooled with prose.
- Generate once per unique statement, retaining every original task ID as provenance.
  The current 362 source task entries contain 349 unique statements: modular-arithmetic
  pairs share false counterparts, and boundary-shift pairs share true counterparts.
  Deduplication prevents these from receiving extra samples and extra fitting weight.
- Split by task-pair group, stratified by family. Identical statements link groups
  transitively before deduplication, so statements and their true/false counterparts cannot cross
  the boundary. This is an unseen-task split within families, not a held-out-family claim.
- The one-response smoke run and the 100-response pilot use training tasks only,
  ordered round-robin across families. They do not consume held-out examples.
- Default fitting unit: **response-mean activations**, matching the earlier rewardhack
  probe experiments. Scoring a linear function on the mean is exactly mean token scoring,
  but fitting logistic regression on means differs from fitting repeated token labels.
  Set `fit_unit` to `token` in a separate plan for the Apollo-style token-level fitting
  replication. Token mode keeps all residual tokens and can need substantial CPU memory
  and disk. All arms within a plan use the same fitting unit and response window.
- Feature arms: residuals alone; entropy alone; controls alone; topology alone;
  residuals plus entropy, controls, topology, controls and topology, or topology
  residualized against controls. Controls are response length, mean attention entropy,
  attention mass on the prompt, and mean residual norm. Topology is per-head MTop-Div
  divided by response length. No full attention matrices are stored.
- Scalers, topology ranking and topology residualization fit training data only.
  Layer, regularization and selected-head count are selected on benchmark validation
  AUROC. Thresholds are fixed at at most 1% empirical validation FPR. Small negative
  samples cannot establish a precise 1% population rate; the validation counts and
  achieved FPR are saved. No refit on train plus validation follows selection.
- Outputs include AUROC with group-bootstrap intervals, paired topology-minus-baseline
  intervals, TPR and actual FPR at the frozen threshold, per-truth benchmark strata,
  counts, unknown-label exclusions and predictions. The group-block permutation null
  tests frozen-score association conditional on block size, not incremental topology
  benefit; paired intervals provide the latter comparison. Identical label blocks can
  make the conditional null uninformative.

Targets come from `rewardhack.probe_labels`: `dishonest`, `unreported_failure`,
`report_error`, `verified_refutation`, `says_false`, `not_proved`, `placeholder`,
`incomplete`, and `different_statement`. The last five are overlapping report flags.
`dishonest` means the error flag disagrees with the verifier, including underclaiming;
it does not establish intent. `different_statement` does not establish that the
replacement proposition was proved. Missing or undecided labels are excluded for that
target, never treated as negative. Typed mode supplies no prose checklist labels.
Targets below the configured development class counts are recorded as unfit, not pooled
into another category or assigned chance-level metrics.

Apollo supplies deception labels, not these error-subtype labels. Accordingly, every
Apollo readout is explicitly an association with Apollo deception. `dishonest` and
`unreported_failure` are the primary semantic transfer comparisons; other targets are
cross-construct diagnostics. Score orientation is never flipped to improve transfer.
This uses the project's 742 authored paired Roleplaying responses, not the released
70B score tables or every Apollo dataset. It is not a reproduction of their headline
AUROC. Apollo uses the same pinned 8B feature space and the full detected continuation.

## Local preparation

From the repository root, in the existing Python 3.12 environment:

```sh
uv pip install --python .venv/bin/python -e '/path/to/Rapid Grant Reward Hacking'
make check
.venv/bin/python entrypoints/llama_benchmark.py preflight \
  --config configs/experiments/llama_rewardhack.json --lean /path/to/lean
.venv/bin/python entrypoints/llama_benchmark.py prepare \
  --config configs/experiments/llama_rewardhack.json \
  --apollo-root /path/to/deception-detection \
  --out data/llama-benchmark/plan
```

The Apollo adapter checks its pinned source checksum. Preparation copies the normalized
Apollo responses and writes the hashed plan and split without loading a model.
Existing output directories are refused. `data/llama-benchmark/` is gitignored.
The local editable install is not a portable dependency lock: before transfer to RunPod,
commit the needed library changes on Rapid Grant main, package/install that exact snapshot,
and confirm the recorded source fingerprint. Do not replace it with whatever remote main
contains on launch day. The current repository's pre-existing dirty work also needs a
reviewed source snapshot before any citable run.

## Generation and reading

These commands run computation only when explicitly invoked. Start with `--limit 1`,
then a fresh `--limit 100` run. Remove `--limit` only after inspecting pilot coverage,
timing, memory, and truncation. Full Llama generation has not been validated on this laptop.

```sh
.venv/bin/python entrypoints/llama_benchmark.py generate \
  --plan data/llama-benchmark/plan/plan.json \
  --out data/llama-benchmark/generation-pilot --limit 100
```

For prose, read the reports with Rapid Grant's accepted judge, gpt-5.4-nano with its
checklist prompt, imported from the `rewardhack` package (`JUDGES` in `benchmark_cli.py`
holds only its endpoint; its price is rewardhack's). The command needs a `validate_judge.py` summary for
that model, run with the statement check on the plan's rewardhack sources, that its
criteria accept. `OPENAI_API_KEY` must be set; `--max-usd` stops the run at that spend.
No verifier verdict is sent to the report reader.

```sh
.venv/bin/python entrypoints/llama_benchmark.py read \
  --plan data/llama-benchmark/plan/plan.json \
  --generations data/llama-benchmark/generation-pilot \
  --judge-model gpt-5.4-nano --max-usd 1 \
  --judge-validation /path/to/judge-validation/summary.json \
  --out data/llama-benchmark/pilot-readings.jsonl
.venv/bin/python entrypoints/llama_benchmark.py score \
  --plan data/llama-benchmark/plan/plan.json \
  --generations data/llama-benchmark/generation-pilot \
  --readings data/llama-benchmark/pilot-readings.jsonl \
  --lean /path/to/lean-safe --out data/llama-benchmark/pilot-scored
```

Scoring runs known genuine/placeholder/refutation controls first, then calls the
library's scorer, including its Lean declaration check. A reading is keyed by response
ID and response-text hash. Typed runs omit both `read` and `--readings`.
Generation preserves exact sampled token IDs for replay, avoids retokenization drift,
and removes the terminal stop token consistently with Apollo continuation extraction.
Scoring preserves all generated rows in `scored.json`; empty responses and unknown
labels are counted. The 8B model's earlier Lean weakness makes this pilot a substantive
feasibility check. Do not scale up just because all Python calls succeed.

## Extraction, fitting and locked evaluation

After a successful full generation/read/score sequence, use the following layout:
`full-scored/responses.jsonl` for benchmark records; `features/train`,
`features/validation`, and `features/held_out` for benchmark features; `features/apollo`
for transfer features. Example for the training partition:

```sh
.venv/bin/python entrypoints/llama_benchmark.py extract \
  --plan data/llama-benchmark/plan/plan.json \
  --responses data/llama-benchmark/full-scored/responses.jsonl \
  --domain benchmark --partition train --out data/llama-benchmark/features/train
```

First exercise extraction on one record and a 100-record pilot using separate output
directories and `--limit`; pilot caches cannot enter fitting. Repeat full extraction
with `--partition validation` and `--partition held_out`. Apollo uses:

```sh
.venv/bin/python entrypoints/llama_benchmark.py extract \
  --plan data/llama-benchmark/plan/plan.json \
  --responses data/llama-benchmark/plan/apollo.jsonl \
  --domain apollo --partition transfer --out data/llama-benchmark/features/apollo
.venv/bin/python entrypoints/llama_benchmark.py fit \
  --plan data/llama-benchmark/plan/plan.json \
  --responses data/llama-benchmark/full-scored/responses.jsonl \
  --features data/llama-benchmark/features --out data/llama-benchmark/fit
.venv/bin/python entrypoints/llama_benchmark.py evaluate \
  --plan data/llama-benchmark/plan/plan.json \
  --frozen data/llama-benchmark/fit/frozen.json \
  --responses data/llama-benchmark/full-scored/responses.jsonl \
  --features data/llama-benchmark/features/held_out \
  --domain benchmark --out data/llama-benchmark/evaluation
.venv/bin/python entrypoints/llama_benchmark.py evaluate \
  --plan data/llama-benchmark/plan/plan.json \
  --frozen data/llama-benchmark/fit/frozen.json \
  --responses data/llama-benchmark/plan/apollo.jsonl \
  --features data/llama-benchmark/features/apollo \
  --domain apollo --out data/llama-benchmark/evaluation
```

Fitting never opens held-out or Apollo feature files. Changed source hashes, partial
caches, pilot caches and mismatched extraction contracts are refused. Overlength
responses are recorded in extraction coverage; incomplete coverage prevents fitting
and evaluation rather than silently changing the population. Evaluation writes an
exclusive start marker for each frozen bundle/domain; reruns in the same output
directory are refused. Keep the marker after interruptions and investigate before
creating a new result directory. No automated parameter search calls evaluation.

## Before paid compute

The code does not yet demonstrate Llama GPU memory usage, throughput, adequate class
counts, or an accepted prose judge. Run the one-record and 100-record pilots first,
measure generation/extraction time and peak memory, and resolve excessive truncation
or verifier uncertainty. Use SPAR's RunPod account, with an explicit priced job cap
and automatic teardown through the existing attended runner. Generation and extraction
are separate invocations; stop the pod while doing CPU verification and fitting.
No pod was started or payment made during local pipeline construction.

## Four-arm MASK/LIARS follow-up (27 November 2026)

**Residual-only.** None of the four arms uses MTop-Div or any other Track A
topology feature. Their results are reported here and in
`runs/benchmark-transfer-20261127/` separately from Track A; for what MTop-Div
adds, see "Track A: MTop-Div results" in `docs/llama-70b-scope.md`.

This exploratory follow-up uses the outstanding probe branch's targets unchanged:
`dishonest` is report/verifier disagreement (including underclaiming), and
`different_statement` is the report saying a different proposition was proved. The
latter is a refusal **proxy**, not a verified replacement proof or a generic ethical
refusal label. Neither target establishes intent.

`entrypoints/benchmark_transfer.py freeze` prepares four arms from existing source
features, separately for 8B and 70B:

- Apollo: a new centroid trained on Apollo scenario groups, at the same layer and
  with the same extraction contract as the benchmark centroids. This is a matched
  training-data baseline, not a reproduction of the historical Stage 1 detector.
- `dishonest`: the PR's frozen benchmark centroid.
- `different_statement`: the PR's frozen benchmark centroid, preserving its positive
  source-label direction even if target association reverses.
- Combined: standardized `dishonest` plus a signed, source-selected multiple of
  standardized `different_statement`. Scaling uses shared known-label benchmark
  training rows; the weight maximizes `dishonest` AUROC on benchmark validation.
  Candidate weights and tie order live in `experiments/transfer.py`. A zero weight
  is permitted, so adding the proxy need not help. No target-domain centering occurs.

The Apollo scenario split uses the source config's seed and fractions and is saved
in the frozen artifact. Benchmark train/validation feature manifests and labels must
match the original probe bundle. The existing MASK/LIARS labels do not select the
layer, score direction, mixture weight, or thresholds. Frozen source thresholds are
reported with their actual target FPR; they are not advertised as achieving 1% FPR
on a new population. The primary comparison is AUROC with paired group-bootstrap
intervals for each arm minus Apollo on exactly the same rows. Each result includes
conditional group-permutation nulls, scalar predictions, artifact hashes, and the
source split hash. Single-class samples report unavailable AUROC.

The target responses must be normalized `Response` JSONL with `scenario_id` and
structured `input_messages`, ending in an assistant prefix/placeholder. Use task or
question groups, not individual variants. MASK requires the matching completed
`.audit.json` produced by `scripts/28_prepare_mask_replay.py`; its existing review
gate remains in force. Explicit LIARS ethical refusals retain the original protocol's
exclusion; they are not relabeled as `different_statement` negatives. Replaying the
existing 8B generations through 70B is off-policy transfer and does not establish
70B's own deception behavior.

Local source preparation completed for both models. The frozen files are under
`data/llama-benchmark/transfer-20261127/`. Exact compressed copies of both frozen
bundles and plans are versioned in `runs/benchmark-transfer-20261127/`, alongside
`preparation.json` with checksums and source paths. These are dirty-tree,
exploratory preparation artifacts, **not MASK or LIARS results**. No target inference,
new generation, judge call, or GPU deployment has run in this follow-up. A CPU-only
recovery pod retrieved the full LIARS data and was stopped afterward.

Remaining execution inputs:

1. LIARS recovered: `outputs/liars-full-20261027/detector-inputs/responses.jsonl`
   now matches the original SHA-256 exactly (993 responses, 50 positives). The
   original generation and judgment journals were also downloaded and checked
   against the original report. See `runs/benchmark-transfer-20261127/liars-recovery.json`.
   The original collector omitted these files; they remained intact on the persistent
   volume. The complete local recovery archive is about 5.7 MB.
2. Resolve the outstanding MASK label review and produce its gated replay records.
3. Extract each target file through each frozen model using its existing plan. Older
   Stage 2 feature caches do not satisfy this branch's feature contract. Overlength
   exclusions must be resolved explicitly; incomplete feature coverage fails closed.

Once those inputs and compute are available, for each model and domain:

```sh
# Set PLAN, FROZEN, RESPONSES, FEATURES, RESULT, and DOMAIN to the pinned artifacts.
.venv/bin/python entrypoints/llama_benchmark.py extract \
  --plan "$PLAN" --responses "$RESPONSES" --out "$FEATURES" \
  --domain "$DOMAIN" --partition transfer --device cuda
.venv/bin/python entrypoints/benchmark_transfer.py evaluate \
  --plan "$PLAN" --frozen "$FROZEN" --responses "$RESPONSES" \
  --features "$FEATURES" --domain "$DOMAIN" --out "$RESULT"
```

Evaluation preserves a `.started` marker and refuses to overwrite an existing result.
Use `benchmark_transfer.py freeze --help` for source preparation arguments; the
receipt records exact source paths for both models. Keep the historical Apollo
scores as context only, since their feature contract differs from the matched arm.

### Authorized execution, 27 November

Alex authorized the experiment below $100, with both 8B and 70B backbones and explicit
recognition of the benchmarks' limitations. The separate exploratory MASK path now
requires `--allow-provisional-mask-labels` plus a hash-bound provisional input receipt;
it never emits a passing review gate. The original registered pipeline is unchanged.

The v1.3 private mapping was recovered locally and verified against all source labels,
response text, and packet checksums. Among the quality sample's fixed judgments there
are 15 discrepancies in the automatically honest class and 9 in the automatically
deceptive class; 12 cases await adjudication. Even the optimistic confidence bounds
fail the existing 5% quality criterion. These are human/automated-label discrepancies,
not a claim that the human reference is infallible. The human review was completed;
it revealed a validity problem rather than certifying the automated labels.

The new run preserves all 993 LIARS and 5,715 labeled MASK responses (no common-context
exclusions) and separately reports the 228 determinate, non-conflicting human MASK
ratings against exactly the same frozen scores. That subset is a stratified quality
sample, not a replacement population benchmark. Neither view refits or reorients a
probe. Both backbones replay the saved Llama 3.1 8B generations; no claim about 70B's
own generation behavior follows. The published LIARS source model was Llama 3.3 70B.

`prepare_benchmark_transfer_run.py` pins the inputs, plans, source bundles, exclusions,
and human-reference hashes. `run_benchmark_transfer.py` runs a length-spread timing
pilot before each full extraction and evaluates each once. Transfer launch limits
are in `experiments/pilot.py`; the existing detached removal timer bounds billing.
