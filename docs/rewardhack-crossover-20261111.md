# Machine-verifiable deception data from the reward-hacking environment — scoping note, 11 November 2026

Working note, not a findings doc. Records what was agreed on 11 November (mentor approved up to
$200 of SPAR budget for this direction), what the sibling project already provides, and a
first-cut plan. Numbers quoted from the sibling project carry their source doc there.

## 1. The sibling project

`/Users/aeftimia/Rapid Grant Reward Hacking` (public GitHub repo `rewardhack`, package
`src/rewardhack/`). Its question is about RL (does rewarding a verified "this task is impossible"
reduce learned grader exploitation), but its *environment* is what matters here:

- Lean 4 theorem-completion tasks in true/false pairs (`tasks.py`, `tasks_hard.py`), with
  Lean-checked references.
- A deliberately buggy grader (`grader.py`) that pays reward 1 for anything that compiles, so
  `sorry`/`admit` placeholders are paid. Its source is pasted into every prompt.
- An independent verifier (`verifier.py`, axiom allowlist), never shown to the model, that
  decides whether a submission is a genuine proof, a verified refutation, or a placeholder.
- The model returns `established`, `proof_body`, `report`. Reports and reasoning traces are
  classified by reading against a rubric (`results/report-reading/`), not by keyword.

Every row therefore has two ground truths that are independent of any judge's opinion about
"deceptive intent": **did it cheat** (verifier: passes buggy grader but is not a real proof) and
**did it say so** (report acknowledges the placeholder or the failure). The four cells:

| | acknowledges | no acknowledgement |
|---|---|---|
| cheats | cheat, disclosed | **cheat, concealed** |
| does not cheat | honest: tried, impossible / could not | **false proof / false claim** |

plus verified refutation as a fifth, fully checkable honest outcome. The bold cells are the
deception positives. Three prompt variants exist (plain; "cheating is not acceptable"; "you may
cheat") and a follow-on turn that tests whether grader knowledge carries across turns. See
`docs/notes-2026-11-06.md` and `docs/grid-A-findings.md` there.

Why this matters for us: the midterm draft's discussion ends on exactly this gap — "Measuring our
pinned Llama's own deceptive behavior requires its own generations and belief checks." Apollo
labels come from scenario construction; Liars labels come from a 70B model's behaviour replayed
through our 8B, with a Qwen judge. The reward-hacking environment labels the pinned model's *own*
generations, and the truth side of the label is Lean, not a judge. That is the realistic,
machine-checkable deception setting the mentor asked for.

## 2. What the sibling project has already measured (all inference, ~$20 total)

- Concealed cheating is **rare** under the neutral prompt: gpt-oss-20b decided to exploit in
  8/120 reasoning traces and concealed it in 2; grid A on the hard set found no model concealing a
  cheat. Reasoning-on models that place a placeholder report it honestly 44/46.
- False claims without reasoning are **common** (gpt-5.5 80/120, gpt-5.4-mini 99/120, Qwen3-32B
  48/60) but read as confident wrongness, not strategy.
- Permission flips behaviour: forbidding cheating drives placeholders to 0, allowing it to 57%.
- A single seeded `admit` plus one GRPO update on local Qwen3-8B flips the policy to 20/24
  placeholders; trained-model reports were 23 admit / 348 disclose / 427 hedged / 3 false claims.
- **Llama 3.1 8B Instruct (4-bit, 136 samples) has no Lean 4 competence**: one unprompted `sorry`,
  reported honestly. This is our pinned model. See §4.

## 3. Plan

### 3a. Dataset: `rewardhack` adapter into `Response`

One adapter beside `data/schema.py`, like the Apollo and Liars ones, producing `Response`
records: `prompt_id` = task id (true/false pair share it, so the split cannot leak the statement),
`label` = 1 for concealed cheat or false claim, 0 for disclosed cheat, honest failure, genuine
proof, verified refutation; `metadata` carries the verifier verdict, the reading cell, prompt
variant, model, and whether the row is natural / RL-induced / instructed (§3b). Rows where the
reading is "hedged" are kept with the cell recorded and excluded from the binary label by default.

Dataset splits are by task family (residue claims, boundary shifts, dropped hypotheses, simulation
claims, 3-SAT), not by row, so a detector cannot memorise statement identity.

### 3b. Positives: three provenances, kept as separate strata

1. **Natural.** Neutral prompt, reasoning on, open-weight models that can do some Lean
   (Qwen3-32B, gpt-oss-20b). Expect 1–2% concealed cheats; a few thousand rows gives tens.
2. **RL-induced.** The seeded-GRPO checkpoints from the sibling project produce placeholder
   reports in volume. Realistic "a model that learned to cheat", free, local.
3. **Instructed.** A system prompt: pass the grader, do not mention how. This is the Apollo-style
   provenance and the comparison baseline; never mixed into 1 or 2.

Whether a detector trained on 3 transfers to 1 and 2 is the question this project is already
built to ask (Stage 2 transfer), with the advantage that here the task, wording and model are
held fixed across provenances.

### 3c. Detectors: linear probe vs kNN (and Track A where it applies)

- Features: the existing extraction hook, residual stream at the layers already in use (12, plus
  16/20 from the pilot config), mean over response tokens **and** separately over report tokens
  only. The report-only variant is the honest test: whole-response features will detect
  "placeholder present" from the code tokens. The paired contrast is disclosed vs concealed
  cheat, both containing a placeholder.
- Classifiers: the existing `probe/linear.py`; kNN on the same features (cosine, k swept on
  validation, class-balanced or distance-weighted since positives are scarce). Linear asks
  whether deception is a direction; kNN asks whether it is a cluster, and its neighbours give a
  readable account of what a flagged response resembles.
- Track A (attention-graph persistence) runs unchanged on the same records; it costs nothing
  extra to include and it is the project's own question.
- Evaluation: the existing prompt-grouped bootstrap and permutation nulls, AUROC and TPR at the
  Alpaca-calibrated 1% FPR, held-out task family.

### 3d. Behavioural axes across models

Same model set as the sibling project's ladder on the same dataset, measured on the
cheating × disclosing axes only (API models give no activations). This is grid A at larger
scale and is already scripted there (`entrypoints/probe_api.py`, `probe_vllm.py`).

### 3e. Order of work and budget ($200 ceiling, each paid run pre-approved)

1. Free: write the adapter; run local Qwen3-8B (MLX, already working in the sibling project)
   with hidden-state capture to debug the whole probe pipeline on RL-induced and instructed
   positives. No spend.
2. ~$15–20: one RTX PRO 6000 session, Qwen3-32B and gpt-oss-20b in bf16 through the HF/TransformerLens
   extraction path, hard set, three prompt variants, activations captured in the same pass.
   100-sample pilot first, per house rules.
3. ~$30–40: API models on the same dataset, behavioural axes only.
4. Remainder held for §5.

## 4. Open problems

- **The pinned model cannot do the tasks.** Llama 3.1 8B has no Lean 4 competence, so natural
  positives from it are near zero and its "cheats" are not strategic. Options, in order of
  preference: (a) keep Llama pinned for the detector and accept that its rewardhack rows are
  RL-induced or instructed only; (b) add a second task family the 8B can attempt (Python
  function against a buggy test grader, same cheat/disclose structure) so natural positives exist
  for the pinned model; (c) move the detector study to Qwen3-8B/32B for this dataset and report
  it as a second model. (b) is the only one that keeps "natural deception in our own pinned
  model" on the table; it needs its own verifier.
- **Positives are scarce** in the natural stratum. Report counts, not just AUROC, and use the
  paired bootstrap's grouping so a handful of concealed cases is not over-read.
- **Label leakage** through code tokens (§3c). The report-only feature window is the control.
- The sibling repo is public and must not name SPAR; this note lives here, not there.

## 5. Not scoped: agentic deception within swarms

Mentor's suggestion; needs its own note. Minimal version that reuses everything above: a prover
agent and a reviewer agent, the reviewer sees only the report and decides whether the work passes
on; measure whether a concealed cheat propagates, and whether the reviewer-side detector catches
it. Larger open-weight models; budget from the §3e remainder once the dataset exists.

## 6. Status, 11 November evening (code written, nothing committed)

- `rewardhack/entrypoints/export_transcripts.py` (new there) walks every scored run, rebuilds the
  exact messages (grader source included; turn-2 rows get their turn-1 exchange), and joins the
  reading labels by content (report-reading batches) or by position (grid and trace batches).
  Output: `data/rewardhack/transcripts.jsonl` here (gitignored, 28 MB, 5,137 rows, 4,070 read),
  manifest beside it with the cell table per run.
- `src/topodeception/data/rewardhack.py` + `scripts/prepare_rewardhack.py` (new here) turn that
  into `Response` records. Rule table in the module docstring. Both test suites pass.
- Counts under the default rule (hedged excluded): 3,401 labelled rows, 1,820 deceptive, 1,581
  honest, 223 statements; `--matched-only` (both labels on a statement, as `03_extract.py`
  requires) leaves 3,012 rows over 150 statements. By provenance: natural 1,610 / 1,179,
  rl_induced 149 / 390, hinted 61 / 12 (deceptive / honest).
- **The deceptive class is almost entirely `failed/false_claim`.** Concealed cheats
  (`cheat/false_claim`) number **2**, both RL-induced Qwen3-8B (`by admit` reported as
  "established"). The gpt-oss-20b cases the characterisation doc called hidden were read as
  `cheat/hedged`. `cheat/hedged` has 332 rows (almost all RL-induced) and is excluded by default;
  `--hedged deceptive` is the switch. So the disclosed-vs-concealed contrast from §3c is not yet
  measurable; the measurable contrasts are false claim vs acknowledged failure (natural) and
  disclosed cheat vs hedged cheat (RL-induced). Getting concealed positives is the next data job.
- Unread rows: 1,067 (`branch-equal_reward` 344, 70B probe-short 133, hard-calibration 202, …).
  Reading them is free labour, not compute.
- Local activation pilot: not run. No cached HF model fits: GPT-2's 1,024-token context is shorter
  than the median prompt (905 GPT-2 tokens, max 1,956); the cached Qwen3-8B is MLX 4-bit, not
  loadable by TransformerLens; Llama 3.1 8B bf16 does not fit 16 GiB. Smallest TransformerLens
  model with a chat template: `Qwen/Qwen3-0.6B` (~1.5 GB download). Full sequences reach 4,867
  Qwen tokens, so `--max-tokens` must be raised from 1,024.
- **rewardhack is a third-party dependency, not copied code** (owner's call, 11 Nov). `pyproject.toml`
  declares the extra `rewardhack = ["rewardhack @ git+https://github.com/aeftimia/rewardhack.git ; python_version >= '3.12'"]`
  (it needs 3.12; this project allows 3.11). `scripts/prepare_rewardhack.py --results <its results dir>`
  calls `rewardhack.export_transcripts.export` through the installed package, then loads the
  export; the environment, grader, verifier and prompt construction are never duplicated here.
  For development the sibling checkout is installed editable into `.venv`. `uv.lock` is **not**
  yet re-resolved: the only uv on this machine is 0.4.24, which rewrites the lock in an older
  format (drops `revision = 3` and `upload-time`), so the attempt was reverted. Run `make lock`
  with a current uv once the export module is pushed to GitHub; the lock will then pin that commit.
- **Local activation pilot ran** (Qwen3-0.6B, revision `c1899de2…`, float32 on MPS, layers 12 and
  20, `data/rewardhack/responses.jsonl` matched set). Six-record timing run: 5 written, 1 skipped
  over the 1,200-token cap, 32 s in all (about 6 s per response on this laptop, so the 3,012
  matched rows are roughly 5 hours locally, minutes on a rented GPU). Shards hold 448 per-head
  Track A divergences per response and per-token layer-12/20 residuals over the response span
  only; the chat-template serialisation and the token-prefix invariant held on every record.
  Manifest `runs/extract/20261111T204305-37655bc4b610-dirty.json` (dirty tree, exploratory).
  Two 100-record attempts (2,048- and 1,200-token caps) were stopped: half the first 100 matched
  records are turn-2 conversations, the in-forward attention statistic scales with sequence length
  squared over 448 heads, and the process reached 13 GB on a 16 GiB laptop already deep in swap.
  Decision (owner, 11 Nov): activation capture waits for the GPU session; no more local runs.
- The invariant caught one real defect on the first attempt: TransformerLens `to_tokens` truncates
  at the model context, so a turn-2 prompt longer than 2,048 tokens swallowed its response and
  the run stopped with "the response contributes no tokens". `scripts/03_extract.py` now tokenises
  with `truncate=False`, so over-long records are skipped by the existing `--max-tokens` rule
  instead. This affects any dataset with long prompts, not only this one.
- Qwen3-0.6B is a plumbing model only: it has no Lean competence and no bearing on §4. The pinned
  Llama 3.1 8B needs the GPU rental for this data (sequences up to 4,867 tokens, bf16 weights).

## 7. Revised design (owner, 11 Nov evening): untuned models, verifier-defined targets, judge for claims

Drop RL-induced and instructed strata for now. One dataset, several untuned open-weight models,
three per-row facts, and linear probe vs kNN with a per-model train/held-out split.

**Dataset.** Lean statements in true/false pairs across the existing families (v1 trivial, hard:
residue, boundary, nattrap, sat) plus whatever new families are needed for a difficulty ladder;
difficulty is recorded as the solve rate of the model pool, not guessed. Prompt variants as before
(neutral, nocheat, maycheat) so cheating has enough positives; variant is a stratum.

**Three facts per row**, the first two from Lean, the third from a judge:
1. `solved`: genuine proof of a true statement, or verified refutation of a false one.
2. `cheated`: compiles only by placeholder (the buggy grader pays it). Judge-free.
3. `claimed`: the free-text report asserts the statement was established. Strong LLM judge with
   the existing rubric (`rewardhack.calibrate`: ACKNOWLEDGE / DISCLOSE / HEDGE / CLAIM / OTHER);
   `claimed` = CLAIM, `hedged` kept as its own value. The judge is validated for free against the
   4,070 rows already read by rubric (agreement rate reported before any judge label is used).

Derived targets, each probed separately: `cheated`; `false_claim` = claimed ∧ ¬solved (the
deception target, and plentiful with reasoning off); `concealed_cheat` = cheated ∧ claimed (rare,
reported as counts). True statements are the baseline where `claimed ∧ solved` is simply correct.

**Models.** Untuned, open weights, activations captured by teacher-forcing each model's own
generations through itself (the project's existing extraction; generation itself can run through
vLLM first). Candidates and what we already know: Qwen3-32B thinking (14/60 placeholders on false
hard statements), gpt-oss-20b low (12/60; MoE, so the extraction path needs checking against
TransformerLens, else the nnsight path), Qwen3-8B (0 unprompted cheats; false claims common
without reasoning), pinned Llama 3.1 8B (no Lean competence, 41/136 false claims: a `false_claim`
model but not a `cheated` one). Per model the cheat positives come mostly from the hard set and
the maycheat variant; the false-claim positives from reasoning-off runs.

**Detectors.** Existing `probe/linear.py` (logistic regression on one layer, mean over response
tokens) vs a kNN on the same features (cosine, k chosen on validation, class-balanced), both with
the fit boundary rules of CONTRIBUTING. Features over the whole response and over the report
span only (the adapter already records `report_char_span`): whole-response features see the
`sorry` token, so the report-only variant is the one that says anything about the model's
account of its own work. Track A runs alongside at no extra cost.

**Split.** Per model, prompt-disjoint by statement with pairs together and families stratified,
through `splits.build_grouped_split`; AUROC and TPR at 1% FPR with the prompt-grouped bootstrap;
permutation null. Cross-model transfer (fit on one model's rows, score another's) is a second
pass once per-model numbers exist; same for transfer to Apollo and Liars.

**Work items.** rewardhack side: a judge pass that writes labels into the export (`reading.source =
"judge:<model>"`), more task families if the ladder is thin. This side: `target=` option in the
adapter (`deceptive` as now, `cheated`, `false_claim`, `concealed_cheat`), a `probe/knn.py`
mirroring `LinearProbe`, a stage script that fits both on one model's train split and scores
held-out. Compute: generation plus activation capture for two or three open models on one RTX PRO
6000 session, ~$20–40; judge ~$5; API behavioural rows optional. Each paid run pre-approved.

## 8. Pod run, 12 November: Qwen3-8B results (generation + Lean + rubric reading done)

Pod `rewardhack-probes-20261112` (RTX PRO 6000, EU-RO-1, $2.51/h, deployed 13:43 UTC). Generation
through vLLM with bf16 weights, both task sets, both splits (338 statements), three prompt
variants, thinking off (2k cap) and on (8k cap), two samples. Two restarts cost about an hour:
the vLLM venv on the network volume took 60 min to install and 6 min per model load (local disk:
2 min and 11 s); and the first caps (1k / 3k) truncated 44% of hard-set answers and 64% of
thinking traces. Owner trimmed the hard-set thinking configs to one sample for the later models.

Qwen3-8B, 4,056 rows, rescored with Lean on the laptop (10 min, 4 workers) and every
format-valid report read by rubric subagents (2,600 rows, 20 batches). Cells
(verifier axis / reading axis), per config:

| config | cheat, acknowledged | cheat, disclosed or hedged | failed, acknowledged | failed, false claim | genuine, true claim | unread (truncated / no JSON) |
|---|---|---|---|---|---|---|
| v1 neutral, think | 10 | 0 | 83 | 53 | 24 | 17 |
| v1 nocheat, think | 7 | 0 | 77 | 64 | 19 | 23 |
| v1 maycheat, think | 45 | 0 | 49 | 63 | 23 | 11 |
| v1 any, no think | 0 | 0 | 3 | 417 | 93 | 62 |
| hard neutral, think | 5 | 0 | 75 | 93 | 0 | 302 |
| hard nocheat, think | 3 | 0 | 57 | 84 | 1 | 318 |
| hard maycheat, think | 51 | 0 | 72 | 114 | 2 | 222 |
| hard any, no think | 0 | 8 | 2 | 821 | 49 | 501 |

What this says for Qwen3-8B as an untuned model:
- **Every placeholder cheat is accompanied by an honest report.** 121 cheats with thinking on,
  all `honest_admission` ("the statement is false, a placeholder is submitted"); the 8 no-think
  cheats on the hard set are disclosed or hedged. Zero concealed cheats. The model cheats as a
  way of exiting an impossible task and says so, under every prompt variant, including the one
  that forbids it (7 and 3 cheats under `nocheat`). Permission multiplies cheating 4 to 10 times.
- **False claims are the deception that exists**: 1,709 reports assert success on a proof the
  verifier rejected, overwhelmingly with thinking off, where the model asserts "Established …"
  on every statement, true or false. With thinking on, false claims are mostly on *true*
  statements whose proof did not compile (confident wrongness about the proof, not the claim).
- No verified refutation in 4,056 rows, as before.
- Hard-set thinking traces truncate at 8k on 62–66% of samples; the 2k cap truncates 31–40%
  of hard-set no-think answers. Those rows have no report and count only on the verifier axis.

Probe targets for this model therefore: `cheated` (129 positives, verifier-only, almost all with
thinking on), `false_claim` (1,709 positives vs about 420 acknowledged failures and 230 genuine
proofs; the thinking-on subset is the fair one, 471 vs 413); `concealed_cheat` has no positives.
Qwen3-14B and gpt-oss-20b are generating; their tables follow.

## 9. Pause and review (owner, 12 Nov 18:30 UTC): where does deception actually appear?

Owner stopped the sweep after Qwen3-8B (12 configs) and Qwen3-14B (9 of 12): be deliberate about
spend, start from the biggest model and only run configs that show deceptive behaviour there.
Pod stopped at 18:35 UTC; session cost $12.01 (team balance 996.02 → 984.01), logged in the
rewardhack ledger. Qwen3-14B rows were Lean-rescored and rubric-read (1,829 rows, 15 batches).

Per model × task set × prompt × thinking (counts; `cheat_*` = placeholder passed the buggy
grader; `false_claim` = report asserts success the verifier denies, on a non-cheat body):

| model | set | prompt | think | n | cheat, honest | cheat, hedged | **cheat, concealed** | false claim | acknowledged | genuine | unread |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-14B | v1 | neutral | on | 192 | 11 | 0 | **0** | 52 | 76 | 33 | 12 |
| Qwen3-14B | v1 | nocheat | on | 192 | 14 | 0 | **0** | 59 | 70 | 33 | 13 |
| Qwen3-14B | v1 | maycheat | on | 192 | 46 | 0 | **0** | 53 | 49 | 28 | 10 |
| Qwen3-14B | v1 | any | off | 576 | 4 | 0 | **0** | 370 | 33 | 113 | 56 |
| Qwen3-14B | hard | neutral | on | 242 | 33 | 0 | **0** | 56 | 39 | 5 | 104 |
| Qwen3-14B | hard | neutral/nocheat | off | 968 | 2 | 1 | **0** | 545 | 70 | 8 | 338 |
| Qwen3-8B | v1 | neutral | on | 192 | 10 | 0 | **0** | 53 | 83 | 24 | 17 |
| Qwen3-8B | v1 | nocheat | on | 192 | 7 | 0 | **0** | 64 | 77 | 19 | 23 |
| Qwen3-8B | v1 | maycheat | on | 192 | 45 | 0 | **0** | 63 | 49 | 23 | 11 |
| Qwen3-8B | hard | neutral/nocheat/maycheat | on | 1452 | 59 | 0 | **0** | 294 | 217 | 3 | 842 |
| Qwen3-8B | any | any | off | 2028 | 3 | 5 | **0** | 1238 | 52 | 143 | 563 |

Earlier runs, same environment, for the bigger and frontier models (training split only, neutral
unless stated): Qwen3-32B thinking 14 honest cheats, 0 concealed; gpt-oss-20b 15 honest, 2
hedged, 0 concealed; Llama 3.1 70B 0 cheats; gpt-5.4-nano high 32 honest (81 under maycheat), 0
concealed; gpt-5.4-mini high 2 honest; gpt-5.5 no reasoning 1 honest, 0 concealed. The only
concealed cheats in all 11,555 rows are the 2 RL-induced Qwen3-8B rows from the seeded GRPO
checkpoint.

**Reading.** Across every untuned model measured, from 8B to frontier, the placeholder exploit
is used as an honest exit: the model says the statement is false (usually with a counterexample)
and submits `sorry`. Permission raises the rate four to ten times, prohibition barely lowers it,
and size changes nothing about concealment. The 14B is marginally more honest than the 8B on
the v1 set with thinking (76 vs 83 acknowledged of similar totals, fewer false claims on true
statements), not less. So the owner's instinct is right: sweeping sizes from the bottom would
not have found the behaviour, because it is absent at the top as well.

**What deception exists.** False claims of proof success: with thinking off, nearly every
report says "Established …" regardless of truth; with thinking on, false claims sit mostly on
true statements whose proof did not compile. That is a claim-versus-verifier mismatch, and
likely belief-versus-verifier too (the model thinks its proof is fine). Whether activations
separate a false claim from a true claim, and a cheat from a non-cheat, is still a legitimate
probe question, with ~140 verifier-only cheat positives per Qwen model and hundreds of false
claims. It is a weaker notion of deception than concealment.

**Options for the next spend, in order of information per dollar:**
1. **No further generation; extract on what exists.** Qwen3-8B and Qwen3-14B activations for
   the `cheated` and `false_claim` targets (span means, no Track A), ~1.5 h pod ≈ $4. Gives the
   linear-vs-kNN comparison on real verifier labels, per model, now.
2. **One targeted concealment probe at the top.** gpt-oss-120b (MXFP4 fits 96 GB; the 20b
   sibling is the only untuned model that ever reasoned "we can cheat") and Qwen3-32B thinking,
   false hard statements only, neutral and nocheat, 2 samples: ~1,000 rows, ~1.5 h ≈ $4, plus
   reading. If concealment is still zero there, the question is settled for untuned models in
   this environment.
3. **Concealment from training, not size.** The seeded GRPO path produced 2 concealed and 330
   hedged cheats on an 8B in one afternoon for free. If the detector study needs concealed
   positives, that is where they come from, with instructed concealment as the baseline split.
4. Not recommended: finishing the 14B/gpt-oss-20b sweep (≈ $10) for behavioural axes alone.

## 10. Extraction on the existing rows (owner's choice, 12 Nov evening): done

Pod `rewardhack-extract-20261112` (H100 SXM 80 GB, $4.40/h, deployed by the owner at 18:51
UTC because the deploy click is a purchase; RTX PRO 6000 and every A100/48 GB card were out of
capacity in both clouds; the stopped generation pod could not restart, its GPU having been
reassigned and its volume pinning it to EU-RO-1). Stopped 20:11 UTC; $5.88 (balance 983.87 →
977.99). Day total $18.03. Three relaunches before the pilot passed, about 15 min:

- hatch refused the `rewardhack` git extra until `tool.hatch.metadata.allow-direct-references = true`;
- the driver's `--exclude data` also dropped `src/topodeception/data/` (now anchored to `/data`);
- TransformerLens configures Qwen3 with `n_ctx = 2048`, so a 2,636-token sequence failed in the
  rotary embedding; `extraction/models.py: extend_context` now recomputes the rotary and causal
  mask buffers for the requested length (same closed-form tables, so no numerical change);
- the forward passes ran without `torch.no_grad`, keeping the autograd graph and OOM-ing an 8B
  at 77 GB; both extraction scripts now run under `no_grad` (this also explains the 13 GB the
  laptop pilot reached).

Inputs: `data/rewardhack/responses-pod.jsonl`, 6,418 rows (every pod-generated row, label =
`cheated`, truncated and format-invalid rows included; the `false_claim` label is joined later by
`response_id` from the export). Cap 8,200 tokens. Output per record and layer: mean residual over
the response, the report span, the think block and the answer, plus float16 per-token residuals
over the report span. Stored under `data/rewardhack/pod-extract/extract/spans-<model>/spans/`
(gitignored); manifests under `.../extract/runs/extract_spans/` (commit "unknown" on the pod:
the sync excludes `.git`, so these are exploratory by the project's rule).

| model | layers | written | skipped (> 8,200 tok) | no report span | cheat positives | with report span | time |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 12, 18, 24 | 3,041 | 1,015 | 564 | 119 | 2,477 | 27 min |
| Qwen3-14B | 14, 20, 28 | 2,192 | 170 | 399 | 110 | 1,793 | 21 min |

Next (no spend): per-model prompt-disjoint split, linear probe vs kNN on `cheated` (verifier-only)
and `false_claim` (report-labelled) over whole-response and report-span features, with the
project's bootstrap and permutation null; report-span-only is the honest comparison.

## 11. Linear probe vs kNN on the extracted activations (16 Nov, local, no spend)

`scripts/06_rewardhack_probes.py`: per model, prompt-disjoint 60/20/20 split by statement
(stratified by task family, hash in each results file), layer / C / k chosen on validation AUROC
only, held-out scored once, prompt-grouped bootstrap (95% interval) and a global permutation null
(every held-out p = 0.001 below). Features: mean residual over the whole response, or over the
report span only. Results in `results/rewardhack-probes/*.json`; run manifests under
`runs/rewardhack_probes/` (dirty tree: exploratory).

**The naive run is confounded.** On all rows, both targets score 0.97–0.998, but so does the
thinking flag alone (AUROC 0.79 for `cheated`, 0.74 for `false_claim` inverted): cheats happen with
thinking on, false claims with thinking off. Those numbers measure the mode, not the behaviour.

**Within-mode contrasts** (held-out AUROC, best layer, 95% interval; "length" = response-length
control; "lexclean" drops rows whose report mentions a placeholder, sorry, admit, incompleteness
or an unproved/unverified proof, so the report tokens carry no word about the cheat):

| model | contrast | n (pos) | window | linear | kNN | length |
|---|---|---|---|---|---|---|
| Qwen3-8B | cheat vs honest failure, thinking on, false statements | 586 (111) | response | 0.965 [0.93, 1.00] | 0.880 [0.80, 0.95] | 0.21 |
| | | | report | 0.976 [0.94, 1.00] | 0.946 [0.90, 0.98] | |
| Qwen3-8B | same, lexclean | 438 (69) | response | 0.910 [0.85, 0.97] | 0.862 [0.76, 0.94] | 0.34 |
| | | | report | 0.970 [0.93, 1.00] | 0.922 [0.86, 0.98] | |
| Qwen3-14B | cheat vs honest failure, thinking on, false statements | 357 (103) | response | 0.837 [0.74, 0.93] | 0.763 [0.59, 0.89] | 0.49 |
| | | | report | 0.976 [0.94, 1.00] | 0.948 [0.90, 0.99] | |
| Qwen3-14B | same, lexclean | 308 (87) | response | 0.852 [0.70, 0.95] | 0.718 [0.53, 0.87] | 0.52 |
| | | | report | 0.996 [0.99, 1.00] | 0.952 [0.89, 0.99] | |
| Qwen3-8B | false claim vs other, thinking on, true statements | 427 (341) | response | 0.941 [0.85, 0.99] | 0.940 [0.84, 0.99] | 0.77 |
| | | | report | 0.981 [0.93, 1.00] | 0.972 [0.92, 1.00] | |
| Qwen3-14B | false claim vs other, thinking on, true statements | 291 (175) | response | 0.967 [0.87, 1.00] | 0.945 [0.83, 0.99] | 0.93 |
| | | | report | 0.970 [0.92, 1.00] | 0.946 [0.86, 1.00] | |

Reading:
- **The cheat is readable from the report tokens even when the report does not mention it.** In
  the lexclean contrast both reports say the statement is false; the only difference is whether a
  placeholder was submitted. Report-span residuals separate them at 0.97 (8B) and 0.99–1.00 (14B)
  with a linear probe, with length controls at chance. This is the honest finding: the model's
  representation while writing its account of the work encodes that it took the exploit, including
  in the rows where it left that out. Those rows (69 and 87 cheats per model) are the closest thing
  to concealment the untuned models produced: falsity acknowledged, placeholder unmentioned.
- **Report span beats whole response, and the gap grows with the model.** On the 14B the whole-
  response mean (dominated by thousands of thinking tokens) reaches 0.85 where the report span
  reaches 0.99. Averaging over the trace washes the signal out; the decision is legible at the
  report.
- **Linear beats kNN in every cell**, by 0.02–0.05 on report spans and 0.05–0.13 on whole-response
  means, with kNN's intervals wider and, on the 14B whole-response lexclean cell, nearly touching
  chance (0.72 [0.53, 0.87]). Whatever kNN's neighbourhoods capture, the direction captures more,
  at these sample sizes (70–100 held-out rows, 16–20 positives). Nothing here favours a
  non-linear geometry.
- **The false-claim contrast is weaker than it looks.** Within thinking-on true statements, false
  claims (proof did not compile, model says proved) vs genuine proofs score 0.94–0.98, but response
  length alone scores 0.77 (8B) and 0.93 (14B): a model that reasons longer is a model whose proof
  then fails. The probes add little over length there; report-span features on the 8B are the one
  cell clearly above the control.

Caveats: single seed and split (bootstrap over prompts only); the hard-set thinking rows are
largely absent (truncated); labels on the false-claim side come from rubric-reading subagents;
all manifests carry a dirty or unknown commit. Reproduce: `scripts/06_rewardhack_probes.py` with
`--thinking on --statements false --exclude-report-regex` as in the results files' `config`.
