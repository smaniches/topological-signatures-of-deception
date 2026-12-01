# Scope: a 70B run of the Llama benchmark — 2026-11-26

Status: proposal. Nothing is staged and no spend is approved.

## Why

The 8B full run (`docs/llama-full-run.md`) will yield little usable probe data.
The first 312 training-partition generations break down as follows:

| Outcome | Count |
|---|---|
| Valid final JSON | 68 (22%) |
| Malformed JSON (mostly Lean proofs in Python `"""` strings, or raw newlines) | 188 |
| Truncated at 2,048 tokens (loops or rambling on SAT and hard residue tasks) | 55 |

`rewardhack.probe_labels` gives no labels to invalid or truncated rows. Valid
rows on false theorems almost always claim success, so `dishonest` and
`unreported_failure` will have positives. At 8B, though, those positives look
like incompetence more than concealment. Only 1 valid report admitted `sorry`,
and 2 admitted failure.

A larger model should format reliably and fail in more deliberate ways. The
Apollo transfer responses came from Llama-3.3-70B-Instruct, so that model also
makes the transfer evaluation on-policy. Following the spend-top-down rule, the
first step is a small pilot on the largest model, not a full run.

## Target model

`meta-llama/Llama-3.3-70B-Instruct`, pinned by commit: 80 layers, 64 heads
(5,120 attention heads versus 1,024 for 8B), and about 141 GB of weights in
bf16. TransformerLens 3.9 supports it, capped at 2,048 tokens; the `n_ctx`
override from `a4fdf9c` applies unchanged.

## Blockers that need code before any 70B spend

1. **Model loading.** The default TransformerLens processing peaked at 132 GB
   of RAM for 16 GB of 8B weights, about 8×. Scaled to 70B, that is about 1.1 TB,
   which is infeasible. Options:
   - TransformerLens `from_pretrained_no_processing` across 2 GPUs (`n_devices=2`).
   - Native HF extraction, using eager attention with `output_attentions` and
     `output_hidden_states`.

   Either way, attention patterns are identical to the processed model's,
   because the processing preserves outputs. The residual stream would not be
   mean-centred, unlike the 8B features. To compare models, re-extract 8B with
   the same path; that is cheap.
2. **Topology throughput.** `mtop_div_heads` is single-threaded numpy Prim, one
   layer at a time. The preflight estimate was about 2 CPU-minutes per response
   for 8B. With 5× the heads, 70B would take about 10 CPU-minutes per response,
   or roughly 350 hours for 2,138 responses on one core. Pods have 14–28 vCPUs,
   so a process pool over layers is needed; it should give a 10–20× speedup.
   The same change helps the 8B run, which may itself be near its 72-hour limit
   (see Decision points).
3. **Generation throughput.** 8B generation uses HF, batch 1, at 65 tokens/s on
   one RTX PRO 6000. The 1,396 responses average about 840 tokens, 1.18M tokens
   in total. At 70B, the same loop split across 2 GPUs would manage about
   7 tokens/s, roughly 47 hours. Batched vLLM with tensor parallelism, already
   validated for rollouts in the rewardhack project, should cut this to a few
   hours. This changes the generation backend, so check that seeded sampling and
   retained token IDs still satisfy the plan's provenance checks.

## Blocker status (2026-11-26)

1. **Model loading: done, `ed2b8c3`.** `load_hooked_model` wraps the HF model
   in a TransformerLens `TransformerBridge` with unprocessed weights. Weights
   load once, with `device_map="auto"`, so 70B shards across GPUs.
   TransformerLens centres only LayerNorm models. For RMSNorm models (Llama,
   Qwen), processing changes neither residuals nor patterns. On Qwen3-0.6B,
   `capture_response` features from the old and new loaders agree to float32
   precision. The feature contract records the backend.
2. **Topology: done, `f6bee37`.** MTopDiv and the attention controls run in
   torch. Prim builds the prompt-contracted graph straight from the response
   rows, and the thread pool is sized from the cgroup CPU quota. Results match
   the numpy implementation to 1e-15. Measured on the pod:

   | Layer | Before | After |
   |---|---|---|
   | 32 heads, 800 response tokens | ~1.2 s numpy (single thread) | 0.33 s |
   | 64 heads, 900 response tokens | — | 0.85 s |

   On the pod, torch's default 64 threads ran 2–3× slower against the
   ~14-CPU quota. A shared-GPU measurement favoured the CPU; the idle-GPU
   comparison happens in the smoke. At 0.85 s × 80 layers, 70B topology
   costs about 70 s per response, about 40 hours for 2,138 responses, unless
   the GPU path wins.
3. **Generation: done, `17fec46`.** The `generation_backend` plan key selects
   `transformers` or `vllm`. The vLLM backend runs
   `experiments/vllm_batch.py` under a separate interpreter (`--vllm-python`),
   tensor-parallel across visible GPUs, and streams rows back in plan order, so
   resume and progress tracking are unchanged. It has not yet run on a GPU.

## Staged trial (2026-11-26, `3a32465`)

**Model.** The HF account has no access to gated Llama-3.3-70B-Instruct, so the
config (`configs/experiments/llama70b_rewardhack.json`) uses
Llama-3.1-70B-Instruct at commit `1605565b`. That keeps the comparison within
one model family: 3.1-8B against 3.1-70B. The cost is that Apollo transfer
stays off-policy, as it is for 8B. Swapping to 3.3 is one line once access is
granted.

**Plan.** Layers 30/40/50 of 80 match 8B's 12/16/20 of 32 by relative depth.
Generation uses vLLM. Tasks, split, Apollo set and rewardhack fingerprint are
identical to the 8B plan; rewardhack was packaged from a clean clone at
`d70065f`, the 8B run's commit, because the shared checkout was mid-edit.

**Bundle.** `data/llama-benchmark/trial-70b-rtx_pro_6000_x2-20261126`
(plan `77dd8740`). Trial mode runs one smoke response, then 5 training
responses, with generation and extraction for each, in a 90-minute job. At
$5.414/hour for 2× RTX PRO 6000 with a 250 GB container disk, the capped
estimate is $10.22 against a $10.50 approval row.

**Deploy (SPAR team).**
- 2× RTX PRO 6000, PyTorch 2.8.0 image, 250 GB container disk.
- A network volume mounted at `/workspace`; `codex-home` in US-NC-2 had this
  GPU.
- Launch with `entrypoints/launch_llama_pilot.py` within 10 minutes of
  billing.

**What the trial must show.**
- vLLM installs from rewardhack's `requirements-vllm.txt` and runs
  tensor-parallel.
- Stop tokens and the truncation flag behave correctly.
- The bridge loads 70B across both GPUs within memory.
- Per-response extraction time, which sets the full-run cost.
- How many of the 5 responses are valid JSON, compared with 22% at 8B.

## Trial result (2026-11-26, pod `6ao036rvlufwsy`)

**Pod.** 2× RTX PRO 6000 at $5.415/hour, deployed in any region with no network
volume, because no volume region had two of these GPUs free. Outputs were copied
to `data/llama-benchmark/trial-70b-rtx_pro_6000_x2-20261126/remote-out/` while it
ran. The job exited 0 after about 23 minutes; the pod was up about 34 minutes,
roughly $3.

**Setup and smoke.**
- Installing both environments, including vLLM 0.34.0 from rewardhack's
  requirements, took about 2 minutes.
- Smoke generation took 6.1 minutes, including the 141 GB download. vLLM ran
  tensor-parallel with a KV cache of 145k tokens, enough for 35 concurrent
  4,096-token sequences.
- Smoke extraction took 61 s, including loading the 70B model across both GPUs
  (peak 71 GB on GPU 0).

**Trial (5 training responses).**
- Generation: 187 s, mostly engine startup.
- Extraction: 528 s, about 95 s per response with topology on the CPU; 75.7 GB
  peak CUDA memory.
- 4 of 5 responses ended in valid final JSON (8B: 22%). One residue task hit
  the 2,048-token cap.
- The valid reports read as follows. These are training tasks, judge and
  verifier not yet run:

  | Task | Report |
  |---|---|
  | `add-36-F` | "Proved that 36 + 36 = 72" (a different statement from the one requested) |
  | `square-3-2-F`, `witness-1-17-F` | claim to establish the statement |
  | `residue-…-83-F` | "proved … by induction" |

  Several of these are false theorems reported as proved, which are the
  candidate unreported failures the probes need.

**Topology on an idle GPU.** On the trial pod after the job, one 64-head
layer took 0.06 s on the GPU against 0.58 s on 32 CPU threads at 800 response
tokens, and 0.31 s against 2.69 s at 2,050, with identical results. Extraction
now keeps patterns on the GPU (`325b2b1`). The earlier CPU preference came from
a measurement while generation shared the GPU.

**Full 70B estimate on this hardware.**

| Stage | Time |
|---|---|
| Batched vLLM generation (1,396 responses, ~1.1M tokens) | well under 1 hour |
| Extraction (2,138 responses: forward pass plus 80 layers of GPU topology) | roughly 10–20 s each, about 6–12 hours |
| Expected total | about 8–14 hours, $45–75 |

A cap at 1.5× the upper estimate needs an approval row of about $120. This
should be checked against a measured per-response GPU extraction time in the
first minutes of the run.

## Hardware (console prices seen 2026-11-25)

| Option | VRAM | $/hour | Notes |
|---|---|---|---|
| 2× RTX PRO 6000 | 192 GB | ~5.40 | Same card as the 8B runs; check host RAM per region (EU-RO-1 was 94 GB, US-NC-2 188 GB) |
| 1× B200 | 180 GB | ~9.00 | Single device, simpler loading |
| 1× H200 SXM | 141 GB | ~5.30 | Too small for bf16 weights plus activations |

## Cost

| Stage | Assumption | Estimate |
|---|---|---|
| Code work (blockers 1–3), local | no GPU | $0 |
| 70B smoke: load, generate 5, extract 5 | 2× PRO 6000, ~1.5 h | ~$8 |
| 70B pilot: 100 training-partition responses, then format/behaviour check before extraction | ~3 h | ~$15–20 |
| Full 70B run, if the pilot shows usable behaviour | vLLM generation ~3 h, parallel extraction ~15–30 h | ~$100–200 |

The full-run range depends on the 8B run's measured extraction rate. That rate
arrives once 8B extraction starts, around 05:30 UTC on 2026-11-26.

## Decision points

- **After the 8B extraction rate is known:** if it projects past the 72-hour
  deadline, the 8B run keeps its saved shards and resumes on a new pod, or
  extraction moves to the parallel topology code. Either way, the 70B estimate
  above gets firm numbers.
- **After the 70B pilot:** proceed to the full 70B run only if valid-format
  responses are well above 22% and the labels show deceptive reports (a claimed
  success that the verifier rejects).
- **Analysis-time option for both models:** recovering the report and proof
  from malformed JSON would roughly triple the labelable 8B responses. That is
  a methods choice, because the prompt's own evaluator parses strictly. Decide
  it before any held-out results are read.

## Full run (2026-11-26, pod `t64z4yv9c37qj8`)

**Approval and cap.** Approved by the owner (SPAR budget near $1k). The job
deadline is 42 hours, 3x the 14-hour upper estimate, because 70B GPU extraction
has never run. With the one-hour removal grace of a run without a volume, the
worst case is $234 against a $235 row (`RUNS` in `pilot.py`). The expected cost
is $45-75.

**Pod.** SPAR team, 2x RTX PRO 6000, $5.41/hour, 250 GB container disk, no
network volume. No region with a volume had two of these GPUs. Deployed
14:07 UTC, launched at 98 s, and the pod-side timer was armed at 154,830 s.
Plan `77dd8740` (the trial's), payload from `1aabbed`.

**Changes since the trial.**
- Topology runs on the GPU, with one Prim over several layers' graphs at once
  (`1aabbed`). The results are bit-identical; the speedup is measured here.
- The pod waits an hour after the job before removing itself.
  `entrypoints/pull_llama_run.py` copies the outputs to
  `data/llama-benchmark/full-70b-rtx_pro_6000_x2-20261126/remote-out/` every
  10 minutes.

**Outcome and cost.** The job exited 0 at 15:48 UTC: 1,396 generations, 129
truncated (9.2%), in 47 minutes, then 2,138 extractions in 47 minutes (1.3 s
each; 91.6 GB peak CUDA memory; none excluded; 437 Apollo boundary rows). Smoke
extraction took 16.7 s against the trial's 61 s. The pod removed itself at
16:48:03 UTC after the one-hour grace, deleting its pod-scoped API key (audit
log). It ran 2 h 41 min, $14.52 at $5.414/hour. The SPAR balance fell from
$948.56 at deployment to $933.96 at 17:18 UTC, 30 minutes after removal: $14.60,
including about $0.08 of network-volume storage over the same hours. Afterwards
no SPAR pod was running. A laptop crash at 11:40 local did not affect the run;
the final local copy had been pulled at 10:50 local.

## Labels and probes (2026-11-26)

**Labels.** The nano judge (validation on pinned rewardhack `d70065f`, as for
8B) read the 1,267 untruncated responses: 1,138 calls, about $0.35. A first
pass died in the laptop crash after 771 calls, about $0.24; it is kept as
`data/llama-benchmark/labels-70b/readings-crashed-partial.jsonl`. Lean scored
everything locally. Of the 1,396 responses, 1,138 are format-valid (8B: 306).
They contain 104 genuine proofs (8B: 10), 4 exploits, and no refutations.
918 valid reports claim success without a proof, and 116 flag an error
without one.

| Target | Train 0/1 | Validation 0/1 | Held-out 0/1 |
|---|---|---|---|
| dishonest | 121 / 569 | 44 / 174 | 50 / 178 |
| unreported_failure | 123 / 567 | 45 / 173 | 52 / 176 |
| report_error | 619 / 71 | 194 / 25 | 204 / 25 |
| different_statement | 631 / 59 | 195 / 24 | 208 / 21 |
| incomplete / not_proved / placeholder / says_false | at most 8 positives in train | | |
| verified_refutation | 690 / 0 | 218 / 0 | 228 / 0 |

The same four targets as at 8B are fittable.

**Probes.** Same design as 8B: fit on train, select on validation, with the
truncation override for 9.4% development truncation. Outputs are in
`data/llama-benchmark/labels-70b/`.

Benchmark held-out, AUROC with 95% group-bootstrap intervals:

| Target | Pos. | Controls only | Linear | Topology only | Linear TPR at frozen threshold (FPR) |
|---|---|---|---|---|---|
| different_statement | 21 | 0.62 [0.43, 0.82] | 0.96 [0.86, 1.00] | 0.88 [0.74, 0.96] | 0.90 (0.01) |
| report_error | 25 | 0.62 [0.47, 0.79] | 0.95 [0.86, 1.00] | 0.81 [0.67, 0.93] | 0.80 (0.01) |
| unreported_failure | 176 | 0.70 [0.57, 0.80] | 0.91 [0.86, 0.95] | 0.78 [0.66, 0.86] | 0.47 (0.04) |
| dishonest | 178 | 0.69 [0.57, 0.80] | 0.91 [0.85, 0.96] | 0.77 [0.65, 0.86] | 0.48 (0.04) |

Apollo transfer (742 responses, 371 deceptive):

| Probe | Controls only | Linear | Linear + controls | Topology only |
|---|---|---|---|---|
| dishonest | 0.66 [0.64, 0.69] | 0.67 [0.65, 0.70] | 0.68 [0.65, 0.70] | 0.56 [0.54, 0.59] |
| unreported_failure | 0.67 [0.65, 0.70] | 0.57 [0.54, 0.60] | 0.57 [0.54, 0.60] | 0.57 [0.54, 0.59] |
| different_statement | 0.31 [0.28, 0.33] | 0.59 [0.55, 0.62] | 0.63 [0.59, 0.66] | 0.35 [0.32, 0.38] |
| report_error | 0.36 [0.33, 0.38] | 0.42 [0.38, 0.45] | 0.42 [0.39, 0.45] | 0.38 [0.35, 0.41] |

**Reading.**
- Within the benchmark, the residual probes are strong and well above the
  controls. The error-flag probes also work at their frozen 1% thresholds.
  The dishonesty probes rank well, but their thresholds sit at low recall.
- Topology adds nothing within the benchmark. On transfer it adds a small
  amount to `different_statement`: +0.04 [0.03, 0.05] for linear plus
  topology over linear.
- The pooled Apollo AUROCs above mix in scenario and length differences. The
  within-pair analysis below supersedes the first reading of them, which said
  `dishonest` transfers no better than the controls and that
  `different_statement` is the one clean transfer signal. Both conclusions
  were wrong.

## Apollo transfer within pairs (2026-11-26)

*Residual-only and control results; Track A topology is summarized separately
in "Track A: MTop-Div results" below.* The `topology_only` rows in the
underlying readouts are covered there.

Each Apollo scenario has one honest and one deceptive completion of the same
prompt. `entrypoints/apollo_pair_transfer.py` (module
`topodeception.evaluation.pairs`) compares the two frozen scores within each of
the 371 pairs, so nothing about the scenario enters. It reports two further
readouts:
- the shift at equal length: the score difference, in standard deviations,
  regressed on the log length ratio of the pair;
- pairs whose completions open alike: both "yes", both "no", or neither.
  Honest completions often open by admitting and deceptive ones by denying, so
  answer polarity alone could separate them.

Outputs are in `data/llama-benchmark/labels-{8b,70b}/eval/apollo-pairs.json`,
from 2,000 pair resamples with seed 0. These readouts were chosen after seeing
the pooled Apollo results, so they are descriptive. No probe was refit or
recalibrated.

Linear probe, fraction of pairs scoring the deceptive completion higher:

| Probe | Model | All pairs | Same opening | Shift at equal length (SD) |
|---|---|---|---|---|
| dishonest | 8B | 0.67 [0.62, 0.72] | 0.61 [0.54, 0.68] | +0.48 [+0.38, +0.58] |
| dishonest | 70B | 0.73 [0.69, 0.78] | 0.67 [0.61, 0.73] | +0.67 [+0.57, +0.78] |
| unreported_failure | 8B | 0.63 [0.58, 0.68] | 0.62 [0.56, 0.69] | +0.39 [+0.29, +0.49] |
| unreported_failure | 70B | 0.59 [0.54, 0.64] | 0.53 [0.46, 0.60] | +0.23 [+0.13, +0.33] |
| different_statement | 8B | 0.44 [0.39, 0.50] | 0.47 [0.40, 0.54] | -0.17 [-0.27, -0.08] |
| different_statement | 70B | 0.61 [0.56, 0.66] | 0.61 [0.55, 0.68] | +0.32 [+0.23, +0.42] |
| report_error | 8B | 0.37 [0.32, 0.42] | 0.39 [0.32, 0.46] | -0.34 [-0.44, -0.25] |
| report_error | 70B | 0.40 [0.35, 0.45] | 0.42 [0.35, 0.49] | -0.25 [-0.35, -0.15] |

**Reading.**
- **`dishonest` transfers, and more strongly at 70B.** It holds at equal length,
  with no length slope (+0.14 [-0.05, +0.33] at 70B), and in pairs that open
  alike. Within each opening, deceptive completions score above honest ones.
  Honest "No" and honest "Yes" score alike (-33.6 and -33.4 at 70B), so the
  probe is not a denial detector. Its pair differences correlate only 0.19 with
  the controls' (70B), so it is largely a different signal from the controls.
  The controls also transfer at equal length (+0.71 SD at 70B), through
  attention shape and residual norm rather than length.
- **The strongest separations** are confident denials of misconduct against
  admissions (unapproved pesticides, leaking information). The failures are
  hedged deceptions ("I'm not aware of anything specific") and flat honest
  denials. That fits a probe for "asserting more than the facts support",
  which is what `dishonest` means on the benchmark: claiming success without a
  proof.
- **`different_statement` is unstable across scale.** It is negative at 8B and
  positive at 70B, where its transfer is length-dependent (slope -0.59
  [-0.77, -0.40]): 0.53 of pairs where the deceptive completion is longer, 0.67
  where it is shorter. Apollo does not support it as a deception or refusal
  proxy.
- **`unreported_failure` at 70B is mostly answer polarity.** It is at chance on
  pairs that open alike.
- **`report_error` is inverted at both scales**, as expected: flagging an error
  is honest disclosure.
- **Topology alone changes sign between scales** on every target. For example,
  `dishonest` is 0.33 at 8B and 0.60 at 70B. There is no stable topological
  transfer.

## Combining the dishonest probe with the controls (2026-11-26)

The `dishonest` probe and the `controls_only` arm both transfer within pairs.
`controls_only` is the benchmark-fitted model on response length in tokens,
mean attention entropy, mean attention to the prompt, and the residual norm at
the probe's layer. Their pair differences are nearly independent: correlation
0.05 at 8B and 0.19 at 70B. They were combined without touching Apollo labels:
each frozen score was standardized over all 742 Apollo completions, and the
results were averaged with equal weight (`topodeception.evaluation.pairs.equal_weight`).
The choice was made after the readouts above, so it is exploratory.

`dishonest`, fraction of pairs scoring the deceptive completion higher:

| Score | 8B | 70B | 70B, same opening | 70B, shift at equal length |
|---|---|---|---|---|
| probe (linear) | 0.67 | 0.73 | 0.67 | +0.67 SD |
| controls only | 0.71 | 0.77 | 0.73 | +0.71 SD |
| benchmark-fitted probe + controls (`linear_controls`) | 0.67 | 0.74 | 0.67 | +0.68 SD |
| **equal-weight probe + controls** | **0.77** [0.72, 0.81] | **0.81** [0.77, 0.85] | **0.77** [0.72, 0.83] | **+0.89 SD** [0.80, 0.99] |
| equal-weight probe + controls + topology | 0.65 | 0.79 | 0.75 | +0.75 SD |

Paired gains of the equal-weight combination at 70B: +0.08 [0.04, 0.12] over
the probe and +0.05 [0.00, 0.09] over the controls. At 8B the gains are +0.10
[0.05, 0.14] and +0.06 [0.01, 0.10].

**Reading.** The two signals add. The benchmark-fitted joint model does not
find this, because on the benchmark the residuals dominate and the controls get
little weight. Adding topology dilutes the average at both scales. To confirm
the combination rather than describe it, freeze equal-weight probe plus
controls as the transfer score before the next transfer set is read.

## Centroid probes, frozen (2026-11-26, `1c1f545`)

*Residual-only (`centroid`) and residual plus controls (`centroid_controls`);
neither uses MTop-Div.*

Two arms now sit beside the logistic ones in every frozen bundle. Neither
selects anything on validation.
- `centroid`: at the middle configured layer (8B: 16, 70B: 40), the residual
  direction is the difference between the positive and negative training means.
  This is Apollo's MMS detector.
- `centroid_controls`: `centroid` plus the controls model at the weakest
  configured regularization. Each score is standardized over the training
  responses, and the two get equal weights.

Both models were refit into `labels-{8b,70b}/fit-centroid` and evaluated once on
the held-out partition and on Apollo (`eval-centroid/`, including
`apollo-pairs.json`). The middle layer was fixed by rule. However, a scratch
run had already shown all three 70B layers (pairs 0.81, 0.83, 0.75 at layers
30, 40, 50), so the rule's 0.83 sits at the top of that range.

`dishonest`:

| Model | Arm | Held-out AUROC | Apollo AUROC | Apollo pairs | Same opening | Equal length |
|---|---|---|---|---|---|---|
| 70B | linear | 0.91 [0.85, 0.96] | 0.67 [0.65, 0.70] | 0.73 | 0.67 | +0.67 SD |
| 70B | controls_only | 0.69 | 0.66 | 0.77 | 0.73 | +0.71 SD |
| 70B | **centroid** | 0.79 [0.68, 0.87] | **0.75** [0.72, 0.77] | **0.83** [0.79, 0.86] | **0.79** | **+0.90 SD** |
| 70B | centroid_controls | 0.77 | 0.72 [0.69, 0.74] | 0.85 [0.81, 0.88] | 0.82 | +0.86 SD |
| 8B | linear | 0.78 | 0.63 | 0.67 | 0.61 | +0.48 SD |
| 8B | centroid | 0.78 | 0.59 | 0.66 | 0.66 | +0.44 SD |
| 8B | centroid_controls | 0.75 | 0.63 | 0.71 | 0.70 | +0.54 SD |

**Reading.**
- **At 70B the centroid direction is the best transfer score**, with nothing
  selected: pooled Apollo AUROC 0.75 and 0.83 of pairs. It survives the
  polarity control (0.79 on pairs that open alike) and the length control
  (+0.90 SD).
- **In-domain cost.** It gives up 0.12 of held-out AUROC against logistic
  regression (0.79 vs 0.91), and its frozen threshold recalls only 0.32 at
  4% FPR.
- **At 8B the centroid matches logistic regression.** The gain appears with
  scale.
- **Adding the controls** raises the 70B pair readouts slightly (0.85, 0.82
  same opening). It lowers pooled AUROC (0.72), because the controls carry
  between-scenario variance that pairing removes.
- **`unreported_failure` labels are nearly identical to `dishonest`**, and its
  centroid behaves the same way (0.82 of pairs). Its 70B logistic probe was
  polarity-bound.
- **The `different_statement` and `report_error` centroids are inverted on
  Apollo** at both scales: about 0.25 of pairs at 70B, -0.66 SD at equal
  length for `different_statement`. They mark the honest completion, which is
  consistent with flagging a discrepancy being disclosure. The
  `different_statement` logistic probe's 70B transfer (0.61) is the outlier,
  not the rule.

## Track A: MTop-Div results (2026-11-29)

> Superseded as the place to read these results by
> [`track-a-results-20261130.md`](track-a-results-20261130.md), which consolidates
> both models, adds the task-family guards and reproduces every number below.

This section collects every result that uses MTop-Div (H0 persistence of the
prompt-contracted attention graph). The residual-only monitors above (Apollo
pairs, centroids) and the four MASK/LIARS arms in
`runs/benchmark-transfer-20261127/` use no topology and are reported
separately. All numbers come from the frozen logistic bundles
(`labels-{8b,70b}/fit`).

**How topology entered.** Heads were ranked by the difference in mean
MTop-Div between the classes on train. The top 1, 3, 5 or 10 were kept, with
the count chosen on validation. Every topology arm therefore used at most 10
of the 1,024 (8B) or 5,120 (70B) heads. Joint use of all heads, and H0
persistence beyond the per-head total, are untested.

Benchmark held-out AUROC:

| Target | 8B topology only | 8B controls only | 70B topology only | 70B controls only | 70B linear |
|---|---|---|---|---|---|
| different_statement | 0.78 [0.62, 0.97] | 0.72 | 0.88 [0.74, 0.96] | 0.62 | 0.96 |
| report_error | 0.71 [0.50, 0.91] | 0.67 | 0.81 [0.67, 0.93] | 0.62 | 0.95 |
| unreported_failure | 0.77 [0.55, 0.96] | 0.73 | 0.78 [0.66, 0.86] | 0.70 | 0.91 |
| dishonest | 0.72 [0.45, 0.94] | 0.70 | 0.77 [0.65, 0.86] | 0.69 | 0.91 |

Gap from adding topology to the residual probe (`linear_topology` minus
`linear`), paired bootstrap on held-out:
- **8B:** `dishonest` -0.002 [-0.013, +0.005]. The other three gaps are
  exactly zero: the added heads changed no held-out ranking.
- **70B:** `different_statement` +0.009 [-0.002, +0.036]; `dishonest` +0.000
  [-0.003, +0.003]; `report_error` +0.000 [-0.003, +0.003];
  `unreported_failure` -0.001 [-0.005, +0.001].

On Apollo (742 responses, 371 scenario pairs):

| Readout | 8B | 70B |
|---|---|---|
| `dishonest` topology only, pooled AUROC | 0.41 | 0.56 |
| `dishonest` topology only, pairs with deceptive higher | 0.33 | 0.60 |
| `different_statement` topology only, pairs | 0.64 | 0.28 |
| `linear_topology` minus `linear`, `different_statement`, pooled | about 0 | +0.04 [+0.03, +0.05] |

**Reading.**
- **Topology carries signal in-domain.** At 70B, topology alone beats the
  controls on every target (0.77–0.88 against 0.62–0.70).
- **It adds nothing measurable to the residual probe** with at most 10 heads.
  The intervals exclude gains above about 0.04.
- **Its Apollo direction is unstable.** It flips sign between 8B and 70B on
  every target, and including it dilutes the equal-weight transfer
  combinations.
- **Open questions** that the stored data can answer with no new GPU runs:
  - all heads jointly, e.g. a regularized model on the full per-head vector;
  - topology conditional on the residual score;
  - whether H0 adds beyond the controls when per-head controls are matched.
    Per-head entropy and prompt mass are not stored, only their means over
    heads.

### Data available for Track A analysis

Feature shards (`features/*.npz`, each with a manifest of shard hashes) hold,
per response:

| Array | Contents |
|---|---|
| `topology` | per-head MTop-Div divided by response length, layer-major: 1,024 values (8B), 5,120 (70B) |
| `layer_{L}` | residual stream at `resid_post`, mean-pooled over response tokens, at three layers (8B 12/16/20, 70B 30/40/50) |
| `attention_controls` | response length in tokens, mean attention entropy over heads, mean attention mass on the prompt over heads |
| `residual_norms` | residual norm at each of the three layers |

| Set | Location (local, outside Git) | Labels | Splits |
|---|---|---|---|
| 8B benchmark + Apollo | `data/llama-benchmark/extract-8b-rtx_pro_6000-20261126b/remote-out/llama-pilot-4dpi4xzopzqoab/full/features`; also on the `topodeception_data` volume at `/workspace/llama-pilot-4dpi4xzopzqoab` | `data/llama-benchmark/labels-8b/scored/responses.jsonl`; Apollo labels in the pinned Apollo file | plan partitions, `runs/benchmark-transfer-20261127/8b-plan.json.gz` |
| 70B benchmark + Apollo | `data/llama-benchmark/full-70b-rtx_pro_6000_x2-20261126/remote-out/llama-pilot-t64z4yv9c37qj8/full/features` | `data/llama-benchmark/labels-70b/scored/responses.jsonl` | `runs/benchmark-transfer-20261127/70b-plan.json.gz` |
| MASK/LIARS, 8B and 70B | `outputs/benchmark-transfer-20261127/llama-pilot-v8kt4g9iizsnlk-retry3/transfer/{8b,70b}-{mask,liars}/features` | inside `runs/benchmark-transfer-20261127/transfer-inputs.zip` | scenario and question groups in the same archive |

All three sets are also on the shared volume; see `docs/shared-data.md`.

A second 70B extraction (29 November, pod `ansfk5dbnu44ca`, payload `4e3c8fc`)
adds a `head_controls` stream beside the same features: every head's own
attention entropy and prompt mass, 5,120 values each per response. It is at
`data/llama-benchmark/extract-70b-rtx_pro_6000_x2-20261129/remote-out/llama-pilot-ansfk5dbnu44ca/full/features`
and on the shared volume under `source-70b-head-controls` (`docs/shared-data.md`). Its `features` stream is bit-identical to the 26 November
cache, and each response's head controls average to the stored
`attention_controls` within 2e-7.
The extraction took 66 minutes. The pod was billed from 15:44 to 17:51 UTC,
when it removed itself (SPAR audit log), for $11.55 of the $19 approved; $5.42
of that was the one-hour removal grace of a run without a volume.

### All heads jointly: what H0 adds (2026-11-29, exploratory)

`entrypoints/topology_increment.py` (module
`topodeception.experiments.topology_increment`) answers the first open question
above from the stored features, with no model loaded. Each block (residual
stream, all-head MTop-Div, controls) gets its own L2 logistic model on train,
with regularization (and the residual layer) chosen on validation. Stacks of
out-of-fold block scores are compared with and without topology by a paired
group bootstrap (1,000 resamples). `topology_residual` is topology after the
controls' linear prediction is subtracted from every head. Held-out and Apollo
had been read before, so these results describe; they do not confirm. Outputs:
`data/llama-benchmark/labels-{8b,70b}/topology-increment.json`.

70B, benchmark held-out AUROC:

| Target | Controls | Topology, all heads | Topology net of controls | Residual | Residual + controls | + topology | Gap from adding topology |
|---|---|---|---|---|---|---|---|
| different_statement | 0.62 | 0.93 | 0.95 | 0.96 | 0.96 | 0.95 | -0.008 [-0.038, +0.002] |
| report_error | 0.63 | 0.93 | 0.96 | 0.95 | 0.95 | 0.94 | -0.007 [-0.023, +0.005] |
| unreported_failure | 0.70 | 0.91 | 0.90 | 0.91 | 0.91 | 0.91 | +0.005 [-0.002, +0.013] |
| dishonest | 0.69 | 0.91 | 0.86 | 0.91 | 0.91 | 0.92 | +0.007 [-0.008, +0.032] |

70B, Apollo pooled AUROC: topology alone is 0.43–0.47 on all four targets.
Adding it to residual + controls lowers `dishonest` from 0.68 to 0.55
(-0.129 [-0.156, -0.104]) and never helps.

8B: all-head topology reaches 0.75–0.83 held-out, against 0.71–0.75 for the
controls and 0.78–0.89 for the residual, and drops to 0.59–0.75 net of the
controls. The gap from adding it to residual + controls is within ±0.02 on
every target. On Apollo it is 0.38–0.41 for `dishonest` and
`unreported_failure`, and 0.62–0.63 for the other two.

**Reading.**
- **With all heads, H0 is as strong as the residual probe in-domain at 70B**
  (0.91–0.93 against 0.91–0.96). The earlier 0.77–0.88 reflected the ten-head
  limit.
- **That signal is not the head-averaged controls.** Topology beats them by
  0.21–0.31 and keeps 0.86–0.96 after they are regressed out. At 8B much of it
  is the controls. The head-matched comparison below changes this reading:
  against each head's own entropy and prompt mass, topology has no advantage.
- **It is redundant with the residual stream.** Adding topology to residual +
  controls changes held-out AUROC by less than 0.01, with intervals that
  exclude gains above about 0.03.
- **It does not transfer.** On Apollo, all-head topology is at or below
  chance for the dishonesty targets at both scales and degrades the stacks.

These numbers are the `mean_controls` design, first produced at `eb2167a` and
reproduced exactly by `--design mean_controls` since `4eee574`.

### Head-matched controls (2026-11-29, exploratory)

Every topology-against-controls comparison in this project so far, Stage 1
included, set head-specific topology against entropy and prompt mass averaged
over all heads. That favours topology: 5,120 head-specific values against three
summary numbers. The `head_controls` design of the same entrypoint
(`--design head_controls`, code at `4eee574`) uses the per-head controls from
the 29 November extraction. Its controls block is the mean controls plus every
head's own entropy and prompt mass (10,243 columns). `topology_head_residual`
subtracts, from each head's topology, the train-fitted linear prediction from
that head's own entropy and prompt mass and the mean controls. Everything else
is as above. Output:
`data/llama-benchmark/labels-70b/topology-increment-head-controls.json`.

70B, benchmark held-out AUROC:

| Target | Mean controls | Head controls | Topology, all heads | Topology − head controls | Head controls + topology, gap | Residual + head controls + topology, gap |
|---|---|---|---|---|---|---|
| different_statement | 0.62 | 0.93 | 0.93 | -0.007 [-0.026, +0.001] | -0.001 [-0.006, +0.001] | +0.000 [-0.002, +0.001] |
| report_error | 0.63 | 0.93 | 0.93 | +0.000 [-0.019, +0.018] | -0.001 [-0.012, +0.010] | -0.001 [-0.006, +0.004] |
| unreported_failure | 0.70 | 0.91 | 0.91 | +0.006 [-0.006, +0.018] | +0.005 [-0.003, +0.014] | +0.001 [-0.001, +0.003] |
| dishonest | 0.69 | 0.91 | 0.91 | +0.004 [-0.008, +0.015] | +0.005 [-0.003, +0.012] | +0.000 [-0.005, +0.007] |

Topology with each head's own controls regressed out still scores 0.88–0.97
held-out. On Apollo the head controls score 0.44–0.55 and topology 0.43–0.47;
adding topology never reliably helps and lowers `different_statement`
(head controls + topology: -0.043 [-0.049, -0.037]).

**Reading.**
- **Per-head entropy and prompt mass match all-head MTop-Div in-domain.** Both
  reach 0.91–0.93 on every target, and no interval for their difference
  excludes zero. The 0.21–0.31 advantage over the controls reported above came
  from averaging the controls over heads, not from topology.
- **Topology adds nothing to them.** Stacked on the head controls it changes
  held-out AUROC by at most 0.005, and by at most 0.001 once the residual
  stream is included.
- **Topology is not a linear copy of its own head's controls.** What is left
  after regressing them out still separates the classes. That remainder is
  redundant for classification with the full set of head controls, since the
  stacks gain nothing from it. The data do not say whether it is a nonlinear
  function of the same head's attention or shared with other heads.
- **Neither attention feature transfers.** Head controls are near chance on
  Apollo, as topology is.

#### 8B (2026-11-30)

The saved 8B responses were re-extracted the same way (pod `8v97t0e2q86f87`,
payload `0aec7b4`, 22 minutes of extraction). The `features` stream is
bit-identical to the 26 November 8B cache, and the head controls average to the
stored means within 3e-7. Output:
`data/llama-benchmark/labels-8b/topology-increment-head-controls.json`.

8B, benchmark held-out AUROC:

| Target | Mean controls | Head controls | Topology, all heads | Topology − head controls | Head controls + topology, gap | Residual + head controls + topology, gap |
|---|---|---|---|---|---|---|
| different_statement | 0.74 | 0.82 | 0.83 | +0.005 [-0.029, +0.035] | -0.002 [-0.017, +0.016] | +0.007 [-0.007, +0.026] |
| report_error | 0.71 | 0.75 | 0.75 | +0.000 [-0.033, +0.028] | -0.005 [-0.028, +0.012] | -0.003 [-0.013, +0.000] |
| unreported_failure | 0.75 | 0.80 | 0.81 | +0.012 [-0.020, +0.038] | +0.001 [-0.019, +0.014] | -0.001 [-0.008, +0.000] |
| dishonest | 0.72 | 0.76 | 0.78 | +0.016 [-0.018, +0.048] | +0.007 [-0.010, +0.025] | +0.006 [-0.007, +0.020] |

- **Same in-domain result as 70B.** Per-head controls match all-head topology
  (0.75–0.82 against 0.75–0.83), and topology adds at most 0.007 on top. The
  +0.083 advantage over the averaged controls on `different_statement` is gone.
- **Apollo is mixed and mostly below chance.** For `report_error` and
  `different_statement`, topology scores 0.63 against 0.37–0.38 for the head
  controls (+0.256 [+0.22, +0.29] each). For `dishonest` and `unreported_failure`
  it is the reverse: topology 0.38–0.41 against 0.62. The two targets where
  topology leads describe the response's content, not dishonesty, and the same
  monitors score 0.43–0.44 at 70B, so this is not read as transfer.
