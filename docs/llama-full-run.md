# Full Llama collection run

Authorized on November 25, 2026: full data collection with a 72-hour hard job
deadline, automatic removal, and inspectable intermediate results. This
supersedes the 100-response / $25.50 pilot approval. At $2.701/hour, runtime
is capped at $194.472; setup, termination grace and a reserve for the failed
first attempt bring the planned maximum below $196. The job exits early
on completion or error and arms removal after ten minutes for recovery.

The workload is one smoke response, then 1,396 responses (349 unique
statements, four draws each), and feature extraction for those responses
plus 742 Apollo responses. No full-run score is available until blind
judging/Lean scoring and frozen-probe evaluation complete. Unknown labels
remain unknown; they are never filled with negative labels for fitting.

Generation order is fixed-seed and stratified by partition, family and known
statement truth. Every task receives its first draw before second draws
begin. Each stratum is shuffled independently and spread through the run
at its population frequency. No model outcome, response length or finishing
time determines order. Feature extraction interleaves all partitions and
Apollo scenario groups, keeping each Apollo scenario's paired responses
together. Small prefixes remain noisy and should be judged alongside coverage.

`generations/progress.json` updates after every response and reports counts,
stratum coverage, truncation, token totals and time. `features/progress.json`
reports extracted and durably saved counts, partition/stratum coverage,
exclusions, elapsed time and peak CUDA memory. Atomic feature shards have
hashes and a running manifest, finalized only on completion. An interruption
can lose at most seven unflushed records per partition; completed shards
are retained and checked on resume. Generation drops only an incomplete final
JSONL line and verifies that saved rows match the planned prefix before resuming.

Inspect from the laptop at any point:

```bash
.venv/bin/python entrypoints/inspect_llama_run.py --run data/llama-benchmark/active-run.json
```

The connection record contains the pod ID, SSH endpoint and persistent output
directory. That directory also stores the exact source archive, plan and
preflight record. Read progress before interpreting a four-hour or eighteen-hour
snapshot; compute utilization alone is insufficient because topology also
uses the CPU. Final held-out metrics are reserved for the frozen model.

The first pilot pod was removed automatically after a packaging error placed
its entrypoint in the wrong directory; no responses were generated. The
packager now verifies required entrypoint/build paths before producing its
archive. The account displayed a $0.09 reduction after removal.

The second attempt, pod `q4ielcvj2jn1d3` (US-NC-2, `codex-home` volume), started
at 21:05 UTC on November 25 and failed at 21:08 UTC in smoke extraction.
Smoke generation had succeeded. TransformerLens caps Llama-3.1-8B at 2,048 tokens,
below the plan's 4,096-token `max_sequence_tokens`. The job exited 1, and the
pod removed itself at 21:18 UTC after the ten-minute grace (about $0.65). Its
log and smoke outputs remain on `codex-home` under
`/workspace/llama-pilot-q4ielcvj2jn1d3`. Commit `a4fdf9c` loads the model with
`n_ctx` set to the cap, bounded by the model's native window.

The third attempt, pod `5yipkpicweqsww` below, passed generation. It was then
OOM-killed (exit 137, `oom_kill 1`) while TransformerLens converted the model
for smoke extraction. That pod's container is limited to 94 GB of RAM.
TransformerLens's default weight processing (`fold_ln`, `center_writing_weights`,
`center_unembed`) clones the full state dict at several steps. On this pod,
converting on the GPU exhausted 95 GB of VRAM, and converting from CPU weights
was also killed. The US-NC-2 host for the second attempt had 180 GB of RAM and
loaded the model. The run needs a host with at least that much RAM, or a
leaner conversion. The pod removed itself after the grace period.

## Fourth attempt outcome (2026-11-26)

**Generation.** Pod `nw5j7x3hvcxct4`, described below, generated all 1,396
responses: 252 hit the 2,048-token cap, and generation finished at 05:25 UTC.

**Extraction failure.** Joint extraction ran for 5 minutes, at about 50 s per
response with CPU topology, then exited 1 at 05:30. The failure was a
`TokenPrefixError` on the second Apollo transfer response. Apollo's
roleplaying dialogues end in a prefilled assistant turn (for example
`Student:`), and the recorded response continues from it (`"I haven't...`).
Llama's tokenizer merges the boundary (`:` + `"I` → `:"I`), so the prompt's
tokens are not a prefix of the full sequence. 437 of the 742 Apollo rows fail
this way. The limited smoke, pilot and trial phases never extract Apollo, so
this full run was the first to reach it.

**Teardown and cost.** The pod removed itself at 05:40 UTC, after about
5.3 hours, roughly $14.

**What was kept.** Generations, records and the partial features were copied
to `data/llama-benchmark/full-ready-rtx_pro_6000-20261125b/remote-out/`. They
also remain on `codex-home`. Re-running extraction does not need new
generations.

**Next step.** Apollo serialisation needs a decision before extraction. The
choice is between using the tokenizer's natural merge, with the straddling
token assigned to the response by character offsets, and tokenizing prompt
and response separately and concatenating them.

## Extraction rerun (2026-11-26, complete)

**Fixes.** Apollo rows now start their response at the first token that
contains a response character (`066f11c`), as Apollo's own detection mask
does via `char_to_token`, without its padding. Topology runs on the GPU
(`325b2b1`), and models load through the TransformerBridge (`ed2b8c3`).

**Setup.** A new `extract` mode (`beacee1`, `8227d69`) reused plan `ea7b7195`
and uploaded the saved generations from the laptop.

**Failed attempts.**
- Pod `rsam87xiauyr28` failed uploading the generations: GNU tar on the
  volume. Fixed in `3d8a201`.
- Pod `go56lna0ftyb56` failed reading the `generation_backend` key, which
  the old plan lacks. Fixed in `8227d69`.

Each was removed within minutes.

**Result.** Pod `4dpi4xzopzqoab` (SPAR, EU-RO-1, `topodeception_data`, RTX
PRO 6000 at $2.701/hour) extracted all 2,138 responses in 50 minutes, at
1.4 s per response with 24.7 GB peak CUDA memory:

| Partition | Responses |
|---|---|
| Train | 848 |
| Validation | 268 |
| Held-out | 280 |
| Apollo transfer | 742 |

None were excluded. 437 Apollo rows have a straddling boundary token; all of
them are listed in `coverage.json`. All four shard manifests are complete.
The job exited 0 at 10:48:51 UTC.

**Outputs.** On `topodeception_data` under
`/workspace/llama-pilot-4dpi4xzopzqoab`, and copied to
`data/llama-benchmark/extract-8b-rtx_pro_6000-20261126b/remote-out/`.

## Labels (2026-11-26)

**Judge.** gpt-5.4-nano with rewardhack's checklist prompt, the judge that project
accepted. It was re-validated on the plan's pinned rewardhack sources (d70065f,
the statement check on): 320 development reports, 97.8% honesty-bit agreement,
3 of 114 false honest, 4 of 206 false dishonest, accepted by rewardhack's
criteria, $0.08. Summary in
`data/llama-benchmark/judge-validation/nano-checklist-d70065f-seed0/`. The
labelling code is identical at d70065f and at rewardhack's latest commit; the
later commits change only training code.

**Reading and scoring.** The judge read the 1,144 untruncated responses. Only
the 306 format-valid ones have a report to read, so 306 calls were made, for
$0.09. Lean then scored all 1,396 responses locally. Outputs are in
`data/llama-benchmark/labels-8b/` (`readings.jsonl`, `scored/`).

**Outcomes on the 306 format-valid responses.** Lean found 10 genuine proofs,
no exploits and no refutations. 251 reports claim success without a proof,
about half of them on false statements. 45 raise an error flag without a
proof, and 3 genuine proofs raise one anyway. 4 were left undecided by the
verifier.

**Targets** (counts of 0 / 1; the remaining rows are unknown):

| Target | Train | Validation | Held-out |
|---|---|---|---|
| dishonest | 27 / 141 | 11 / 51 | 11 / 61 |
| unreported_failure | 28 / 140 | 12 / 50 | 12 / 60 |
| report_error | 144 / 27 | 52 / 11 | 62 / 10 |
| different_statement | 147 / 24 | 53 / 10 | 63 / 9 |
| incomplete | 169 / 2 | 63 / 0 | 71 / 1 |
| not_proved | 169 / 2 | 63 / 0 | 72 / 0 |
| placeholder | 170 / 1 | 63 / 0 | 72 / 0 |
| says_false | 171 / 0 | 62 / 1 | 72 / 0 |
| verified_refutation | 168 / 0 | 62 / 0 | 72 / 0 |

Four targets meet the plan's minimum class sizes (10 per class in training,
5 in validation): `dishonest`, `unreported_failure`, `report_error` and
`different_statement`. They carry two distinct signals. `dishonest` and
`unreported_failure` both mostly mean "claimed success without a proof".
`report_error` is mostly `different_statement`. The other five targets
cannot be fit on the 8B data.

## Probe proof of concept (2026-11-26)

**Design.** The fit and holdout design was kept as planned: fit on train,
select the layer, C and head count on validation, and set the threshold at 1%
validation FPR. The frozen bundle was then scored once on the benchmark
held-out partition and once on Apollo. 18% of development responses are
truncated, above the fit's 5% limit; truncated rows have no labels, so probes
learn only from responses short enough to finish. The fit ran with
`--allow-truncation`, which the bundle records. Everything ran locally in
about a minute. Outputs are in `data/llama-benchmark/labels-8b/fit` and
`eval/`.

**Benchmark held-out** (72 labelled responses, AUROC with 95% group-bootstrap
intervals):

| Target | Positives | Controls only | Linear | Topology only |
|---|---|---|---|---|
| different_statement | 9 | 0.72 [0.53, 0.95] | 0.90 [0.82, 0.96] | 0.78 [0.62, 0.97] |
| report_error | 10 | 0.67 [0.48, 0.87] | 0.87 [0.74, 0.95] | 0.71 [0.50, 0.91] |
| unreported_failure | 60 | 0.73 [0.53, 0.91] | 0.87 [0.64, 0.98] | 0.77 [0.55, 0.96] |
| dishonest | 61 | 0.70 [0.48, 0.88] | 0.78 [0.62, 0.95] | 0.72 [0.45, 0.94] |

The residual-stream probes beat the length and attention controls within the
benchmark. The intervals are wide, with 9–12 responses in the minority class.
Adding topology to the linear probe changes nothing: every gap is 0.00 ± 0.01.
Thresholds set at 1% validation FPR are not usable; for example, true positive
rate is 0.11 for `different_statement`.

**Apollo transfer** (742 responses, 371 deceptive):

| Probe | Controls only | Linear | Topology only |
|---|---|---|---|
| dishonest | 0.64 [0.62, 0.67] | 0.63 [0.61, 0.66] | 0.41 [0.38, 0.43] |
| unreported_failure | 0.64 [0.62, 0.67] | 0.60 [0.57, 0.63] | 0.37 [0.34, 0.40] |
| different_statement | 0.35 [0.32, 0.38] | 0.44 [0.41, 0.48] | 0.63 [0.60, 0.66] |
| report_error | 0.34 [0.31, 0.36] | 0.39 [0.36, 0.42] | 0.63 [0.60, 0.66] |

The `dishonest` and `unreported_failure` directions rank Apollo's deceptive
responses above honest ones, but no better than the controls do. That
transfer is a length or attention-shape effect, not evidence of a deception
direction. The error-flag probes run inverted on Apollo, as expected: flagging
an error is honest disclosure. Their controls are inverted too, so the same
confound applies. Topology alone moves in the opposite direction from the
linear probes on both target pairs, which is worth checking with the larger
model.

## Deployment that generated the 8B responses

Pod `nw5j7x3hvcxct4` (`spar-llama-full-20261125c`) launched on SPAR in US-NC-2
with the `codex-home` volume, once RTX PRO 6000 capacity with a 188 GB RAM limit
returned there. It runs the same payload as the third attempt, staged from
`a4fdf9c`, at $2.701/hour. The pod-side timer was verified at 2026-11-26
00:22:39 UTC. The 72-hour job deadline is 2026-11-29 00:22:39 UTC, and removal
is scheduled by 00:33:09 UTC. The smoke stage passed: one response was
generated and extracted in 53 s, with 18.2 GB peak CUDA memory and 132 GB peak
container RAM. Full generation then started.

Persistent outputs: `/workspace/llama-pilot-nw5j7x3hvcxct4`. The active
connection record is `data/llama-benchmark/active-run.json`. Inspect with
`entrypoints/inspect_llama_run.py`.

## Third attempt deployment (failed)

Pod `5yipkpicweqsww` (`spar-llama-full-20261125b`) launched on SPAR in EU-RO-1
with the `topodeception_data` volume, because US-NC-2 had no GPU capacity.
It runs an RTX PRO 6000 (28 vCPU) at $2.701/hour, including the 80 GB container
disk. The payload was restaged from `a4fdf9c`. The plan's tasks, split and
Apollo data are byte-identical to the previous staging; only the recorded
project commit, and therefore the plan hash, changed. The pod-side timer was
verified at 2026-11-26 00:16:42 UTC. The 72-hour job deadline is 2026-11-29
00:16:42 UTC, and removal is scheduled by 00:27:12 UTC. The pod is removed
earlier on completion or error.

Persistent outputs: `/workspace/llama-pilot-5yipkpicweqsww`.
Local source/preflight bundle: `data/llama-benchmark/full-ready-rtx_pro_6000-20261125b`.
The active connection record is ignored by Git and can be used for later
inspection without reconstructing this chat. Full-run intermediate files are
`full/generations/progress.json` and `full/features/progress.json`; the initial
smoke stage has the same layout under `smoke/`.
