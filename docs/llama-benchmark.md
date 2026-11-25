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

For prose, run the benchmark's report judge through an already-running, validated local
OpenAI-compatible server. This command accepts loopback URLs only. Choose and validate
the judge using Rapid Grant's judge-validation workflow before using its labels for
results; a successful server call is not a validation of label accuracy. Set
`LOCAL_JUDGE_API_KEY` as required by that server (an unauthenticated local server can use
a dummy value). No verifier verdict is sent to the report reader.

```sh
.venv/bin/python entrypoints/llama_benchmark.py read \
  --plan data/llama-benchmark/plan/plan.json \
  --generations data/llama-benchmark/generation-pilot \
  --judge-model VALIDATED_MODEL --judge-url http://127.0.0.1:8000/v1 \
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
