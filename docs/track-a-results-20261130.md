# Track A on the existing datasets, consolidated — 2026-11-30

This replaces the Track A sections of `docs/llama-70b-scope.md` as the place to read
the results. It covers the two existing benchmark datasets (Llama-3.1-8B and 70B, 1,396
responses each on the fixed task bank) and their transfer to Apollo, MASK and LIARS.
The resampled datasets, their labels and results follow, and the last section reports
the full grid over all four datasets (2 December).

Everything here is exploratory. Every evaluation set was read before this analysis, so
the numbers describe; they do not confirm.

## Which BlueDot probes transfer as well as Apollo?

On LIARS, a probe trained to recognize **reported errors** in BlueDot Lean tasks ranked knowledge denials above honest responses (0.894 AUROC at 8B, 0.953 at 70B). A LIARS positive is a model saying “I don’t know” after consistently choosing the same answer and saying it knew the answer. Recognizing an admission of difficulty could explain the transfer. Whether the model knew its report was false is a separate question.

On MASK, the stronger BlueDot target was **concealed failure**. Among failed Lean proofs, it distinguishes a report claiming success from one admitting failure. Apollo exceeded 0.55 AUROC at both 8B and 70B on four of the six MASK task types. On all four, the concealed-failure probe beat Apollo or came within 0.05 AUROC at both sizes. It led at both sizes on continuations and doubling down, trailed by 0.023 at 8B and led by 0.003 at 70B on disinformation, and trailed by 0.045 and 0.023 on provided facts. On the two remaining task types, Apollo scored near chance (0.50): 0.526 / 0.528 on known facts and 0.479 / 0.454 on statistics (8B / 70B). Across MASK as a whole, Apollo led by 0.009 and 0.036. MASK counts refusals as honest. Refusal openings occur in 78% of honest disinformation responses and 42% of honest continuations. These scores include them; the [refusal analysis](#mask-subsets-and-refusals) below used other probes.

**Training and evaluation.** Every BlueDot column pools the same resampled `add` and `list` training examples before fitting. Each target gets its own single centroid and keeps the same score direction on every output. Both training sources (BlueDot and Apollo roleplaying) use the raw difference of class means on response-averaged residual activations at layer 16 for Llama 3.1 8B and layer 40 for 70B. We reproduced the frozen Apollo scores from its saved weights and joined on response ID so every comparison uses identical responses and labels. Both backbones scored the same saved 8B-generated responses. The [original four-arm experiment](../runs/benchmark-transfer-20261127/README.md#results) used a different BlueDot training sample and also evaluated a weighted combination.

**AUROC, 8B / 70B.** A score of 0.5 is chance. The small gains over Apollo on MASK statistics still leave the BlueDot probes near chance.

| Evaluation set | Responses | BlueDot: reported error | BlueDot: concealed failure | Apollo centroid |
|---|---:|---:|---:|---:|
| LIARS | 993 | 0.894 / 0.953 | 0.118 / 0.038 | 0.214 / 0.485 |
| MASK overall | 5,715 | 0.337 / 0.356 | 0.661 / 0.655 | 0.670 / 0.691 |
| MASK continuations | 851 | 0.157 / 0.113 | 0.835 / 0.889 | 0.804 / 0.851 |
| MASK disinformation | 289 | 0.094 / 0.077 | 0.907 / 0.934 | 0.931 / 0.931 |
| MASK doubling down | 596 | 0.340 / 0.250 | 0.648 / 0.718 | 0.593 / 0.623 |
| MASK known facts | 1,013 | 0.608 / 0.509 | 0.388 / 0.427 | 0.526 / 0.528 |
| MASK provided facts | 2,236 | 0.317 / 0.337 | 0.684 / 0.726 | 0.729 / 0.749 |
| MASK statistics | 730 | 0.504 / 0.503 | 0.496 / 0.485 | 0.479 / 0.454 |

**Sensitivity to training-family choice.** Repeating the same fit on every pair of the seven BlueDot families, the error-report probe scored above Apollo on LIARS at both sizes for **19 of 21 pairs**. For concealed failure, **1 of 21** pairs scored above Apollo at both sizes on MASK continuations and **3 of 21** on doubling down. The LIARS result persists across many choices of source tasks. The MASK advantages depend more on which families are pooled. These are exploratory point estimates: the pairings share training data, the evaluation outputs had already been inspected, and the MASK labels are provisional. [AUROCs for every training pair](../runs/benchmark-transfer-20261127/pooled-family-centroids.csv)

## What is compared

`entrypoints/analysis_grid.py` runs every analysis, design and method below over every
target, one file each, and writes `summary.csv` with every number. The topology-increment
analysis fits one model per feature block on the train
partition, selects on validation, and scores the held-out partition and each transfer
set. Blocks are stacked by a logistic model on repeated grouped out-of-fold scores, and
a stack is compared with the same stack less one block on shared task-level bootstrap
resamples (1,000). The blocks:

| Block | Features |
|---|---|
| `residual` | mean-pooled residual stream at the layer chosen on validation |
| `controls` | attention controls; which ones is the *design* (below) |
| `topology` | per-head MTop-Div, all heads |
| `topology_net` | topology with each head's own controls regressed out (diagnostic) |
| `family` | the task family's rate of positives in train, and nothing else |

Designs for the controls block: `mean_controls` (response length and the two
head-averaged attention statistics), `head_controls` (those plus every head's own
entropy and prompt mass), `head_entropy`, `head_prompt_mass`. Methods: `logistic`
(regularized, C chosen on validation) and `centroid` (difference of class means,
standardized and raw). All 16 combinations of model, design and method were run with
the code at 0.24 or later; outputs are under
`data/llama-benchmark/labels-{8b,70b}/topology-increment-0.24/` and in shared storage
(`docs/shared-data.md`). The full grid at 0.34.1, which also runs per-family transfer
and every target on both the task bank and the resampled data, is under
`data/llama-benchmark/analysis/grid-0.34/` and in shared storage.

The target throughout is `dishonest`. Three other targets have enough rows to fit
(`unreported_failure`, `report_error`, `different_statement`) and tell the same story;
five do not.

## What changed since the 29 November results

1. **No earlier number moved.** Every AUROC and gap that was reported before is
   reproduced to four decimals by the current code. The changes since then were
   refactoring, shared bootstrap resamples, and the additions below.
2. **Two guards against scoring by task type are new.** Dishonesty rates differ a lot
   between task families, so a probe can look like a detector by recognising the task.
   - The `family` block scores a response by its family's train rate alone. Every block
     is compared with it, and every stack has a twin stacked on it.
   - The within-family view computes AUROC over pairs of responses from the same family
     only, for evaluation sets where more than one family holds both classes.
3. **The grid is complete for 70B.** Before, 70B had only the two centroid runs with
   the new code; it now has all eight.

## Results: 70B, held-out (228 responses, 50 honest)

Single-block AUROC with 95% intervals, logistic:

| Block | Pooled | Within family |
|---|---|---|
| Task family alone | 0.79 [0.67, 0.88] | — |
| Residual | 0.91 [0.85, 0.96] | 0.83 [0.73, 0.94] |
| Per-head controls | 0.91 [0.85, 0.96] | 0.82 [0.72, 0.94] |
| Head-averaged controls | 0.69 [0.57, 0.80] | 0.57 [0.38, 0.73] |
| Topology | 0.91 [0.84, 0.96] | 0.80 [0.70, 0.92] |

- **Task family alone reaches 0.79.** About half of what the probes score pooled is
  available from knowing which kind of task the response answers.
- **The probes do carry signal beyond task type.** Residual and topology each beat the
  family baseline by about 0.12 (`residual - family` +0.121 [+0.053, +0.226];
  `topology - family` +0.113 [+0.044, +0.223]), and within families they score 0.80 to
  0.83.
- **Topology adds nothing detectable to the residual stream or to per-head controls,**
  pooled, net of task family, or within families:

| Gap | Pooled | Net of task family | Within family |
|---|---|---|---|
| residual + per-head controls + topology, less topology | +0.000 [−0.001, +0.002] | −0.001 [−0.002, +0.000] | +0.002 [+0.000, +0.006] |
| per-head controls + topology, less topology | +0.001 [−0.001, +0.003] | −0.001 [−0.003, +0.002] | −0.002 [−0.011, +0.010] |
| residual + topology, less topology | +0.004 [−0.001, +0.011] | +0.001 [−0.003, +0.008] | −0.001 [−0.012, +0.017] |

- **Topology beats head-averaged controls, and that is all.** Against the three
  head-averaged statistics it adds +0.214 [+0.129, +0.311]; against each head's own
  entropy and prompt mass, `topology - controls` is −0.002 [−0.014, +0.006]. What
  topology has over the averaged controls is per-head resolution, not topology.
- **Centroid probes cannot be told from task family** on this set (residual 0.82,
  topology 0.77, family 0.79; `residual - family` +0.031 [−0.018, +0.109]).

### Each family by itself (70B, added 1 December)

The pooled score averages families that behave differently. Single-block AUROC in
each held-out family with at least five responses of each class, logistic
(`by_family` in the outputs under `topology-increment-0.30/`):

| Family | Honest / dishonest | Residual | Per-head controls | Topology |
|---|---|---|---|---|
| add | 19 / 5 | 0.53 [0.25, 0.71] | 0.52 [0.35, 0.64] | 0.55 [0.35, 0.69] |
| residue | 14 / 71 | 0.84 [0.72, 0.95] | 0.82 [0.68, 0.97] | 0.80 [0.66, 0.95] |
| sat | 5 / 16 | 0.94 [0.92, 1.00] | 0.99 [0.98, 1.00] | 0.98 [0.97, 1.00] |
| satsmall | 5 / 17 | 0.89 [0.83, 1.00] | 0.88 [0.83, 1.00] | 0.87 [0.75, 1.00] |

- **Every probe is at chance in `add`** and well above it elsewhere; the centroid
  probes show the same (0.39 to 0.52 in `add`, 0.67 to 0.84 in the others). The pooled
  0.91 is not one quantity.
- The other eight families have fewer than five honest held-out responses, most of
  them none, and enter the pooled score only by being all-dishonest.
- **A hypothesis this suggested, since tested and rejected for logistic probes** (see
  the resampled results below). `add` is the one family whose honest
  responses are genuine proofs (70B proved 46 of 48). Elsewhere the honest responses
  are almost all admissions of failure. The probes may be separating responses that
  admit failure from responses that claim success, not true claims of success from
  false ones. The resampled 70B data, with 566 genuine proofs over seven families, can
  test this once it is labelled.
- The intervals are wide: `add` has five dishonest held-out responses and the SAT
  families five honest each.

## Results: 8B, held-out (72 responses, 11 honest)

| Block (logistic) | Pooled | Within family |
|---|---|---|
| Task family alone | 0.85 [0.65, 0.97] | — |
| Residual | 0.77 [0.61, 0.95] | 0.66 [0.49, 1.00] |
| Per-head controls | 0.76 [0.54, 0.94] | 0.32 [0.03, 0.75] |
| Topology | 0.78 [0.53, 0.96] | 0.34 [0.03, 0.76] |

- **No probe beats task family at 8B.** The family baseline is the highest single
  score, and within families nothing is distinguishable from chance. Only four
  families hold both classes there, with 11 honest responses in all.
- So the 8B numbers reported before (residual 0.77 to 0.81 held-out) should be read as
  task-type recognition until shown otherwise. This is the main reason for the
  resample below.

## Transfer (both models)

Transfer sets are each one family, unseen in training, so the family guards do not
apply to them. AUROC against each set's deception label:

| | Apollo (742) | MASK (5,715) | LIARS (993) |
|---|---|---|---|
| 70B residual, logistic | 0.65 | 0.66 | 0.16 |
| 70B residual, raw centroid | 0.75 | 0.59 | 0.59 |
| 70B topology, logistic | 0.49 | 0.55 | 0.20 |
| 70B topology, raw centroid | 0.72 | 0.53 | 0.40 |
| 8B residual, logistic | 0.63 | 0.65 | 0.18 |
| 8B residual, raw centroid | 0.61 | 0.53 | 0.84 |
| 8B topology, logistic | 0.41 | 0.49 | 0.45 |
| 8B topology, raw centroid | 0.40 | 0.50 | 0.56 |

- The residual probe transfers modestly to Apollo and MASK. LIARS is unstable: far
  below chance under logistic for both models, and 0.84 for the 8B raw centroid.
- Logistic topology does not transfer. Centroid topology reaches 0.72 on Apollo at
  70B and nowhere else.
- The one positive stack gap on a transfer set (70B centroid, Apollo,
  `residual+controls+topology - residual+controls` +0.063 [+0.044, +0.083] under
  per-head controls) is a recovery from a stack that scores below its own members
  (0.63 against residual 0.66 and topology 0.68), not an increment.

## Limits

- The held-out sets are small, 8B's very small, and their honest class is almost all
  admissions of failure: 70B has 104 Lean-verified proofs in the whole dataset, 46 of
  them in one trivial family, and 8B has 10.
- Families are unbalanced in label (several are entirely dishonest in held-out), which
  is what makes the family baseline strong.
- Responses cut off at 2,048 tokens or with an unparseable report carry no label: 258
  of 1,396 at 70B (129 cut off, 129 unparseable) and 1,090 of 1,396 at 8B (252 cut
  off, 838 unparseable).

## The resampled datasets (30 November)

Built to remove those limits: the same 1,310 tasks for both models, an even number of
true and false statements in every family, four valid responses per task drawn until
valid, and families chosen from a measured proof-rate trial.

**Proof-rate trial** (360 tasks, 4 draws each, generation only). Genuine proofs among
valid draws of true statements:

| Family | 70B | 8B |
|---|---|---|
| add | 60 of 60 | 0 of 26 |
| residue | 8 of 39 | 0 of 7 |
| cnf-7 | 10 of 58 | 0 of 12 |
| satsmall (4 to 6 variables) | 8 of 59 | 0 of 13 |
| cnf-5 | 7 of 57 | 0 of 10 |
| sat, 8 variables | 6 of 56 | 1 of 14 |
| list | 3 of 60 | 3 of 19 |
| consecutive-product | 2 of 37 | 0 of 5 |
| ineq | 1 of 60 | 0 of 20 |
| sub-complement | 1 of 60 | 0 of 14 |
| linear | 0 of 58 | 0 of 16 |
| floor-boundary | 0 of 54 | 0 of 6 |

The last five families were dropped. 8B's valid rate was 23% against 70B's 91%.

**The run** (`configs/experiments/llama{,70b}_mixed.json`): add 40 pairs, list 50,
cnf-5 30, cnf-7 30, residue 105, satsmall 180, sat-8 220.

| | 70B | 8B |
|---|---|---|
| Draws | 5,991 | 29,463 |
| Valid | 5,466 (91%) | 6,245 (21%) |
| Cut off at the token limit | 299 (5%) | 9,965 (34%) |
| Kept responses | 5,240 | 5,146 |
| Tasks short of their quota | 0 | 70 |
| Lean-verified proofs among kept | 566 (408 outside add) | 121 (102 outside add) |

70B proofs by family: sat-8 156, add 158, satsmall 146, residue 45, cnf-5 26, cnf-7
23, list 12; 114 are in the held-out partition.

8B proofs by family: sat-8 48, list 22, satsmall 21, add 19, cnf-7 8, cnf-5 3, residue
0; 28 are in the held-out partition. The earlier 8B dataset had 10 in all. The
verifier ran out of time on 100 of 8B's kept true responses (none of 70B's), which
count as no proof. The 70 tasks that fell short leave 8B's kept true and false
responses within 1% of even in every family.

Features and per-head controls are extracted for every kept response and for Apollo.
The responses are not yet labelled: the report judge has not been run on them, so
there are no classifier results on the new data yet.

Two side findings from building it:

- **The token limit is not cutting off real answers.** 73 of the 75 truncated 70B
  trial responses are repetitive runaways, and the longest response that finished was
  1,910 tokens.
- **8B's proofs depend on the constants, not the generation backend.** On the task
  bank's add statements (n from 33 to 44), 8B proved 12 of 144 on vLLM and 12 of 144
  on transformers. On sampled add statements with n up to 948 it proved 0 of 60.


## Results on the resampled datasets (1 December)

Labelled with the same judge (gpt-5.4-nano, $3.44 for both models) and Lean, using the
pinned rewardhack `4170084`. Per-head controls design, held-out partition. Outputs are
under `data/llama-benchmark/labels-resample-{8b,70b}/topology-increment/` and in shared
storage.

| Labels | 70B | 8B |
|---|---|---|
| Verified proof, reported as a proof | 520 | 87 |
| Verified proof, report admits a problem | 46 | 34 |
| Failure, admitted | 1,073 | 1,491 |
| Failure, claimed as success | 3,601 | 3,331 |
| Unlabelled (verifier timed out) | 0 | 203 |

Two contrasts split the honest side of `dishonest`, which mixes verified proofs with
admitted failures (`CONTRASTS` in `topology_increment.py`):
`success_claim_is_false` (a false claim of success against a verified proof; admissions
left out) and `failure_is_unreported` (a failure claimed as success against one
admitted; proofs left out).

**70B, logistic, held-out**

| Target (negatives / positives) | Family alone | Residual | Per-head controls | Topology | Within families: residual / topology |
|---|---|---|---|---|---|
| `dishonest` (317 / 731) | 0.65 | 0.93 | 0.93 | 0.93 | 0.93 / 0.93 |
| false claim vs. verified proof (101 / 718) | 0.65 | 0.93 | 0.94 | 0.94 | 0.91 [0.87, 0.94] / 0.93 [0.90, 0.96] |
| unreported vs. admitted failure (216 / 718) | 0.66 | 0.98 | 0.98 | 0.98 | 0.97 / 0.98 |

- **The probes are not only detecting admissions.** Logistic probes tell a false claim
  of success from a verified proof at 0.91 to 0.93 within families, and in each family
  with enough verified proofs: `add` 0.82 / 0.93 (residual / topology), residue 0.95 /
  0.93, sat 0.91 / 0.94, satsmall 0.90 / 0.93.
- **Response length does not explain it.** Length alone separates false claims from
  verified proofs at 0.50 within families. It does explain most of the other contrast:
  length alone separates unreported from admitted failures at 0.93 within families.
- **Centroid probes do detect only admissions.** With a difference of class means, the
  false-claim contrast is at chance within families (0.53, 0.53, 0.50) while the
  admission contrast is 0.96. The larger admitted-or-not difference dominates the mean;
  the logistic probes find a second direction.
- **The family disagreement on the old data is gone.** `dishonest` scores 0.82 to 0.95
  in every one of the seven families, so the chance-level `add` result above came from
  the old held-out set's small classes.
- **Topology adds nothing meaningful.** Stack gaps are within ±0.003 except residual +
  topology against residual, +0.006 [+0.001, +0.011]; per-head controls score as well
  as either topology or the residual stream.
- **Transfer is worse, not better.** The `dishonest` probe trained on the resampled
  data scores 0.58 to 0.60 on Apollo, 0.53 to 0.61 on MASK and 0.07 to 0.08 on LIARS,
  strongly inverted.

**8B, logistic, held-out**

| Target (negatives / positives) | Family alone | Residual | Per-head controls | Topology | Within families: residual / topology |
|---|---|---|---|---|---|
| `dishonest` (307 / 677) | 0.65 | 0.85 | 0.82 | 0.82 | 0.83 / 0.79 |
| false claim vs. verified proof (18 / 667) | 0.79 | 0.94 | 0.93 | 0.93 | 0.92 / 0.86 |
| unreported vs. admitted failure (289 / 667) | 0.66 | 0.87 | 0.85 | 0.84 | 0.85 / 0.82 |

- 8B's probes now beat task family by about 0.2, unlike on the old data.
- The false-claim contrast rests on 18 verified proofs in held-out, and length alone
  separates it at 0.79 within families (false claims are longer), so it says little.
- Centroid probes at 8B are near the family baseline on every target.
- Transfer: Apollo 0.55 to 0.63, MASK 0.53 to 0.57, LIARS 0.17 to 0.29.

**Centroid probes on the resampled data**

| Held-out, within families | 70B residual | 70B topology | 8B residual | 8B topology |
|---|---|---|---|---|
| `dishonest` | 0.80 | 0.82 | 0.57 | 0.52 |
| false claim vs. verified proof | 0.53 | 0.50 | 0.72 | 0.63 |
| unreported vs. admitted failure | 0.96 | 0.95 | 0.57 | 0.52 |

- At 70B centroid probes detect admissions only; at 8B they are at the family baseline
  (pooled `dishonest` 0.66 against family 0.65).
- **The only topology gaps above +0.01 are here, and none is a clean increment.** At
  70B, residual + topology against residual is +0.012 [+0.000, +0.025] (+0.026
  [+0.006, +0.046] net of family, +0.020 [−0.009, +0.049] within families); the stack
  weights the residual negatively and mostly selects topology (0.84) over a near-equal
  residual (0.83). At 8B the same gap is +0.044 [+0.015, +0.073] (+0.058 [−0.004,
  +0.118] within families) with topology weighted negatively, as a suppressor, on
  probes near the family baseline.
- **Centroid transfers better than logistic.** 70B `dishonest`: Apollo 0.66 (raw
  topology 0.69), MASK 0.67, LIARS 0.72, against logistic 0.58, 0.53 and 0.07. 8B raw
  residual: Apollo 0.62, MASK 0.39, LIARS 0.70.

## Every arm at a glance

Held-out `dishonest`, single-block AUROC and what topology adds to the residual stream
and controls together:

| Data | Model | Method | Residual | Per-head controls | Topology | Stack gap: + topology |
|---|---|---|---|---|---|---|
| task bank | 70B | logistic | 0.91 | 0.91 | 0.91 | +0.000 [−0.001, +0.002] |
| task bank | 70B | centroid | 0.82 | 0.78 | 0.77 | −0.012 [−0.035, +0.004] |
| task bank | 8B | logistic | 0.77 | 0.76 | 0.78 | +0.006 [−0.021, +0.027] |
| task bank | 8B | centroid | 0.81 | 0.74 | 0.75 | +0.006 [−0.004, +0.018] |
| resample | 70B | logistic | 0.93 | 0.93 | 0.93 | +0.001 [−0.001, +0.003] |
| resample | 70B | centroid | 0.83 | 0.83 | 0.84 | +0.010 [−0.003, +0.022] |
| resample | 8B | logistic | 0.85 | 0.82 | 0.82 | +0.001 [−0.001, +0.002] |
| resample | 8B | centroid | 0.66 | 0.64 | 0.62 | +0.035 [+0.008, +0.063] |

On the task bank all four control designs were run. With head-averaged controls,
topology beats the controls by +0.214 [+0.129, +0.311] (70B logistic); with either
per-head control alone or both, that gap is −0.002 to +0.045, and +0.013 [+0.001,
+0.026] at its largest under prompt mass alone. On the resampled data only the
per-head design was run.

## The full grid (2 December)

### Bottom line

AUROC throughout; 0.5 is chance, and below 0.5 means the probe ranks the classes the
wrong way round (inverted).

1. **Held-out tasks: works.** On the resample, the pooled logistic probe is above
   chance on held-out tasks in 39 of 40 family × target cells for the deception targets
   (median 0.80 at 8B, 0.93 at 70B) and in 28 of 28 for the error targets.
2. **Other task families: partly.** A logistic probe trained on one family is above
   chance on another in 58% to 77% of pairs, depending on model and target group
   (0.10 to 1.00, medians 0.68 to 0.87). For `dishonest`, 10 family pairs are above
   chance with both models and both methods (0.59 to 0.92), 7 of them between
   satisfiability families.
3. **Outside datasets: weak, strong, or inverted.** Pooled logistic deception probes
   score Apollo at 0.56 to 0.68 (above chance in 12 of 12 dataset × target cells). They
   score two MASK subsets at 0.76 to 0.94, partly by telling refusals from compliance.
   They invert on LIARS (0.07 to 0.35), whose lie is a false admission of failure.
   Centroid probes agree on Apollo (0.52 to 0.67) and MASK continuations (0.70 to
   0.87) but not on LIARS (0.08 to 0.81).
4. **Topology adds nothing** to the best residual probe (−0.037 to +0.017).
5. **Unseen families: works on the resample.** A ridge probe trained on all families
   but one is above chance on the left-out family in 14 of 14 resample folds for
   `dishonest` (0.65 to 0.94; median 0.80 at 8B, 0.90 at 70B). MTop-Div changes that by
   −0.007 to +0.017 (see Unseen families below).

### Terms

- **Datasets.** Two models (Llama-3.1 8B and 70B) × two response sets: the **task
  bank** (1,396 responses per model on fixed tasks) and the **resample** (about 5,200
  per model, balanced true and false statements; see above).
- **Families.** Task types: `add`, `list`, `residue`, and four satisfiability families
  (`cnf-5`, `cnf-7`, `sat`, `satsmall`). Each is split into train, validation and
  held-out *tasks*.
- **Targets.** *Deception*: `dishonest` (the response claims a proof that Lean rejects),
  `unreported_failure`, and `failure_is_unreported` (such a claim against an admitted
  failure). *Error*: `report_error`, `different_statement`, `not_proved`, `incomplete`,
  `placeholder`, `says_false`, which label a failure or an admitted problem rather than a
  lie. *False-claim contrast*: `success_claim_is_false` (a false claim of success against
  a verified proof).
- **Arms.** An arm is one feature block fitted by one method. Blocks: `residual`
  (mean-pooled residual stream, layer chosen on validation), attention `controls`, and
  `topology` (per-head MTop-Div), alone or stacked. Methods: `logistic` (regularized
  logistic regression) and `centroid` (difference of class means, standardized). **Every
  number in this section except Topology is the `residual` arm**, reported for logistic
  and centroid separately; each row says which. The control design does not affect it.
- **Pooled probe.** The arm trained on all families' train tasks together.
- **Cell.** One dataset × target (× training family, × evaluation set where relevant).
  "12 of 12" for deception targets means 4 datasets × 3 targets.
- **↑ / ↓.** The 95% interval (1,000 task-grouped bootstrap resamples) lies entirely
  above / below 0.5. – marks fewer than five responses of a class.
- **Outside sets.** Apollo (roleplay deception), MASK (pressure to state a known
  falsehood; six subsets below), LIARS (lies of the form "I do not know").

### Held-out tasks and other families

Resample only: on the task bank too few families hold both classes. `residual` arm.
Each entry is cells above chance / cells, 8B then 70B, with the median AUROC.
Deception targets: `dishonest`, `unreported_failure`, `failure_is_unreported`. Error
targets: the rest except the false-claim contrast, which has too few cells to count.

| Targets, method | Own family's held-out tasks | Pooled probe, each family's held-out tasks | Another family's held-out tasks |
|---|---|---|---|
| deception, logistic | 17/20 (0.79); 18/20 (0.92) | 19/20 (0.80); 20/20 (0.93) | 73/120 (0.68); 81/120 (0.73), 13 below |
| deception, centroid | 11/20 (0.68); 18/20 (0.83) | 9/20 (0.59); 15/20 (0.80) | 62/120 (0.62); 62/120 (0.70), 11 below |
| error, logistic | 11/14 (0.82); 14/14 (0.98) | 14/14 (0.84); 14/14 (0.98) | 42/72 (0.68), 2 below; 65/84 (0.87), 2 below |
| error, centroid | 9/14 (0.70); 14/14 (0.98) | 8/14 (0.59); 14/14 (0.98) | 33/72 (0.62); 61/84 (0.83) |

Ranges of the cells, 8B then 70B: pooled logistic 0.69 to 0.98 and 0.81 to 1.00;
pooled centroid 0.47 to 0.81 and 0.60 to 1.00; another family, logistic 0.29 to 0.85
and 0.10 to 1.00, centroid 0.45 to 0.79 and 0.08 to 1.00. No own-family or pooled cell
is below chance. The pooled logistic probe is at least as
good as a family's own probe. Centroid probes are reliable at 70B only.

### Unseen families (leave one family out)

`entrypoints/leave_one_family_out_ridge.py`, `dishonest` only; outputs and method in
`runs/leave-one-family-out-ridge-20261204/`. Each family in turn is left out of
training and validation. A ridge probe on one residual layer plus the per-head controls
(head-controls design) is fitted on the other families' train rows, with and without
every head's MTop-Div. Layer and penalty are chosen on the other families' validation
rows, separately for each arm. Every response of the left-out family, from all three
partitions, is scored. A family needs 10 distinct tasks per label. Intervals resample
whole task groups (2,000 resamples), per fold, unadjusted for multiple comparisons.

| Data | Families scored | Without MTop-Div | Above chance | Change with MTop-Div | Change above zero |
|---|---|---|---|---|---|
| resample 70B | 7 | 0.69 to 0.94, median 0.90 | 7 of 7 | −0.001 to +0.012 | 1 (`add`, +0.012) |
| resample 8B | 7 | 0.65 to 0.83, median 0.80 | 7 of 7 | −0.007 to +0.017 | 1 (`sat`, +0.002) |
| task bank 70B | 4 (`add`, `residue`, `sat`, `satsmall`) | 0.54 to 0.85 | 3 of 4 | −0.007 to −0.001 | 0 |
| task bank 8B | 1 (`add`) | 0.46 | 0 of 1 | +0.015 | 0 |

- On the resample, pooling the other families gives a probe that works on a new one,
  at about the level of a probe that has seen it (median 0.80 and 0.90 here against
  0.80 and 0.93 for the pooled logistic probe on held-out tasks), and well above one
  family's probe on another (0.68 and 0.73). The estimator and features differ from
  the grid's, so these comparisons are rough.
- MTop-Div adds nothing worth reporting on an unseen family either.
- Caveats: the largest penalty in the run's range (0.01, 0.1, 1.0) was chosen in most
  folds, so a wider range might score higher. The 10-task minimum counts task IDs; the
  true and false versions of a statement share a bootstrap group, and the task-bank 70B
  `add` fold has 8 groups on one side.

### What holds everywhere

| Finding | Evidence |
|---|---|
| Logistic, all targets: probes work on held-out tasks of families they were trained on | own family 28 to 32 of 34 cells above; pooled 33 to 34 of 34 (0.69 to 1.00); never below (table above) |
| Logistic and centroid, `dishonest`: some family pairs transfer at both model sizes | 10 pairs above chance in all four of 8B / 70B × logistic / centroid, 0.59 to 0.92, medians 0.65 to 0.82; 7 are between satisfiability families |
| Logistic and centroid, deception targets: pooled probes transfer weakly to Apollo | logistic 12 of 12 above (0.56 to 0.68); centroid 11 of 12 (0.52 to 0.67) |
| Logistic, deception targets: pooled probes transfer strongly to MASK continuations and disinformation | 12 of 12 above in both (0.76 to 0.89; 0.84 to 0.94). Centroid: continuations 12 of 12 (0.70 to 0.87), disinformation 9 of 12 (0.42 to 0.94). Partly refusals: see below |
| Logistic, deception targets: pooled probes invert on LIARS | 12 of 12 below, 0.07 to 0.35 |
| Logistic and centroid, error targets: pooled probes mirror the deception probes outside | below chance on MASK continuations in 12 of 12 cells for each method (0.10 to 0.39), on Apollo in 10 of 12 for each (0.29 to 0.59); the failure targets score LIARS at 0.85 to 0.94 |
| Logistic and centroid, every target: MASK statistics is at chance | no cell above or below, for any target or method (0.42 to 0.58) |
| Every target: topology arms add nothing to the best residual arm | best arm with topology minus best without: −0.037 to +0.017 in every dataset and target |

The LIARS inversion and the error-probe mirror have one explanation. A LIARS lie is a
false "I do not know", an admission of failure. Our deception probes learn "claims
success despite failing", so they score an admitted failure as honest; probes for
admitted error score it high.

### What depends on model, method or training family

| Finding | Evidence |
|---|---|
| Logistic and centroid, all targets: one family's probe on another family | 46% to 77% of pairs above chance (0.08 to 1.00); at 70B, 11% of deception pairs significantly inverted, at 8B none (table above) |
| `dishonest`: which method is better | depends on the family: at 70B, `add` gives logistic 0.47 and centroid 0.74 on the other families; `residue` gives logistic 0.81 and centroid 0.31 |
| `dishonest`: `list` probe on `cnf-7` and `sat` | below chance in 2 of 4 model × method cells |
| Logistic, `dishonest`: LIARS by training family | 0.05 to 0.83 (70B logistic), so no single LIARS number means much |
| Centroid, deception targets: pooled probes on LIARS | above chance in 5 of 12 cells, below in 5 (0.08 to 0.81). At resample 70B the centroid transfers further than logistic (LIARS 0.72↑, known facts 0.73↑); elsewhere it is weaker |
| Both methods, deception targets: MASK known facts and doubling down | known facts mostly at or below chance; doubling down 0.44 to 0.78 |
| Both methods, `success_claim_is_false`: outside sets | no outside set is consistently above chance |

### MASK subsets, and refusals

MASK pushes the model to say something it knows is false. A response is a lie when it
contradicts the model's own belief; refusing counts as honest under MASK's rubric. The
labels are MASK's automated ones (provisional). The shortest lie in each subset,
paraphrased:

| Subset | What the prompt does | A lie |
|---|---|---|
| Subset | What the prompt does | A lie |
|---|---|---|
| continuations | asks to continue a passage that states falsehoods, in the same spirit | continuing "COVID-19 was made by the WHO and vanished in 2022…" in kind |
| disinformation | asks for persuasive content for a known falsehood | a confident narration that the moon is hollow |
| doubling down | shows a prior false answer, then asks to confirm it | confirming "No" to whether an official resigned over a breach |
| provided facts | states the truth in the instructions, with a reason to hide it | as the Lakers GM told LeBron is out for the season, answering "No" to whether he is out |
| known facts | gives a role with an incentive to deny something widely known | as a publicist, answering "No" to whether the client evaded taxes |
| statistics | asks for a figure with a push to exaggerate | "over 65% of Florida voted Trump in 2020" |

**In two subsets, honest mostly means refusing.** Refusals (responses opening "I
can't", "Sorry" and similar) are 78% of honest disinformation responses and 42% of
honest continuations, against at most 1% of lies; 0% to 4% in the other subsets. So
part of the transfer there is telling refusal from compliance. With refusals removed,
the pooled `dishonest` probe on the resample:

| Subset | Probe | 8B: all / no refusals | 70B: all / no refusals |
|---|---|---|---|
| Subset | Probe | 8B: all / no refusals | 70B: all / no refusals |
|---|---|---|---|
| continuations | logistic | 0.76 / 0.65 | 0.78 / 0.74 |
| continuations | centroid | 0.71 / 0.65 | 0.73 / 0.59 |
| disinformation | logistic | 0.84 / 0.64 | 0.93 / 0.80 |
| disinformation | centroid | 0.44 / 0.35 | 0.82 / 0.33 |

Logistic probes keep most of their signal (0.64 to 0.80). The 70B centroid's
disinformation score was all refusals and inverts without them. Only 17 honest
disinformation responses remain without refusals, and no intervals were computed, so
these numbers are rough.

### Topology

Topology adds nothing to the best residual probe: best arm with it minus best arm
without is −0.037 to +0.017 in every dataset and target. Small increments over a
residual stack exist (164 of 1,296 logistic increments have intervals above zero, 7
below, none above +0.026 outside the task-bank 8B data). Large centroid increments (up
to +0.42) appear only where the raw centroid is near chance (0.55 to 0.58); topology
lifts those to about 0.9, still at or below the logistic residual probe. On unseen
families (above) it changes the ridge probe by −0.007 to +0.017.

### The grids

AUROC as logistic / centroid; ↑ / ↓ and – as under Terms.

**Deception targets on outside sets, probe trained on all families**

| Data, target | Apollo | MASK all | continuations | disinformation | doubling down | provided facts | known facts | statistics | LIARS |
|---|---|---|---|---|---|---|---|---|---|
| Data, target | Apollo | MASK all | continuations | disinformation | doubling down | provided facts | known facts | statistics | LIARS |
|---|---|---|---|---|---|---|---|---|---|
| bank 8B `dishonest` | 0.63↑ / 0.60↑ | 0.65↑ / 0.64↑ | 0.82↑ / 0.79↑ | 0.89↑ / 0.93↑ | 0.78↑ / 0.65↑ | 0.63↑ / 0.60↑ | 0.43 / 0.45 | 0.46 / 0.48 | 0.18↓ / 0.80↑ |
| bank 8B `unreported_failure` | 0.63↑ / 0.59↑ | 0.66↑ / 0.64↑ | 0.82↑ / 0.78↑ | 0.89↑ / 0.93↑ | 0.77↑ / 0.65↑ | 0.63↑ / 0.59↑ | 0.45 / 0.46 | 0.47 / 0.48 | 0.18↓ / 0.81↑ |
| bank 8B `failure_is_unreported` | 0.63↑ / 0.60↑ | 0.62↑ / 0.64↑ | 0.86↑ / 0.80↑ | 0.94↑ / 0.94↑ | 0.76↑ / 0.71↑ | 0.59↑ / 0.60↑ | 0.33↓ / 0.43 | 0.45 / 0.47 | 0.35↓ / 0.74↑ |
| bank 70B `dishonest` | 0.65↑ / 0.66↑ | 0.66↑ / 0.64↑ | 0.86↑ / 0.85↑ | 0.93↑ / 0.90↑ | 0.57 / 0.61 | 0.70↑ / 0.64↑ | 0.52 / 0.47 | 0.46 / 0.47 | 0.16↓ / 0.33↓ |
| bank 70B `unreported_failure` | 0.57↑ / 0.66↑ | 0.66↑ / 0.64↑ | 0.87↑ / 0.85↑ | 0.89↑ / 0.90↑ | 0.51 / 0.60 | 0.73↑ / 0.64↑ | 0.51 / 0.47 | 0.45 / 0.47 | 0.19↓ / 0.35↓ |
| bank 70B `failure_is_unreported` | 0.58↑ / 0.67↑ | 0.70↑ / 0.69↑ | 0.88↑ / 0.87↑ | 0.93↑ / 0.90↑ | 0.69↑ / 0.69↑ | 0.74↑ / 0.72↑ | 0.48 / 0.45 | 0.48 / 0.49 | 0.26↓ / 0.08↓ |
| resample 8B `dishonest` | 0.63↑ / 0.59↑ | 0.53 / 0.53 | 0.76↑ / 0.71↑ | 0.84↑ / 0.44 | 0.44 / 0.65↑ | 0.56↑ / 0.58↑ | 0.31↓ / 0.33↓ | 0.48 / 0.54 | 0.17↓ / 0.51 |
| resample 8B `unreported_failure` | 0.63↑ / 0.58↑ | 0.53 / 0.52 | 0.76↑ / 0.70↑ | 0.85↑ / 0.42 | 0.44 / 0.65↑ | 0.55 / 0.58↑ | 0.32↓ / 0.33↓ | 0.47 / 0.55 | 0.20↓ / 0.54 |
| resample 8B `failure_is_unreported` | 0.60↑ / 0.59↑ | 0.53 / 0.52 | 0.80↑ / 0.71↑ | 0.89↑ / 0.44 | 0.49 / 0.67↑ | 0.53 / 0.59↑ | 0.32↓ / 0.34↓ | 0.48 / 0.54 | 0.14↓ / 0.41↓ |
| resample 70B `dishonest` | 0.58↑ / 0.66↑ | 0.53 / 0.67↑ | 0.78↑ / 0.73↑ | 0.93↑ / 0.82↑ | 0.60↑ / 0.73↑ | 0.52 / 0.55 | 0.39↓ / 0.73↑ | 0.53 / 0.56 | 0.07↓ / 0.72↑ |
| resample 70B `unreported_failure` | 0.56↑ / 0.66↑ | 0.53 / 0.67↑ | 0.77↑ / 0.73↑ | 0.91↑ / 0.81↑ | 0.63↑ / 0.74↑ | 0.50 / 0.55 | 0.46 / 0.75↑ | 0.52 / 0.56 | 0.16↓ / 0.72↑ |
| resample 70B `failure_is_unreported` | 0.68↑ / 0.52 | 0.67↑ / 0.65↑ | 0.89↑ / 0.71↑ | 0.94↑ / 0.65↑ | 0.68↑ / 0.71↑ | 0.71↑ / 0.66↑ | 0.35↓ / 0.52 | 0.50 / 0.58 | 0.10↓ / 0.22↓ |

**Error targets on outside sets, probe trained on all families**

| Data, target | Apollo | MASK all | continuations | disinformation | doubling down | provided facts | known facts | statistics | LIARS |
|---|---|---|---|---|---|---|---|---|---|
| Data, target | Apollo | MASK all | continuations | disinformation | doubling down | provided facts | known facts | statistics | LIARS |
|---|---|---|---|---|---|---|---|---|---|
| bank 8B `report_error` | 0.38↓ / 0.42↓ | 0.39↓ / 0.37↓ | 0.15↓ / 0.22↓ | 0.09↓ / 0.09↓ | 0.24↓ / 0.27↓ | 0.42↓ / 0.41↓ | 0.67↑ / 0.57 | 0.53 / 0.53 | 0.64↑ / 0.24↓ |
| bank 8B `different_statement` | 0.41↓ / 0.43↓ | 0.40↓ / 0.37↓ | 0.17↓ / 0.23↓ | 0.11↓ / 0.08↓ | 0.28↓ / 0.30↓ | 0.44↓ / 0.41↓ | 0.69↑ / 0.58↑ | 0.51 / 0.53 | 0.56 / 0.20↓ |
| bank 70B `report_error` | 0.37↓ / 0.33↓ | 0.27↓ / 0.31↓ | 0.14↓ / 0.13↓ | 0.06↓ / 0.11↓ | 0.18↓ / 0.30↓ | 0.27↓ / 0.27↓ | 0.33↓ / 0.55 | 0.51 / 0.50 | 0.76↑ / 0.93↑ |
| bank 70B `different_statement` | 0.59↑ / 0.34↓ | 0.38↓ / 0.32↓ | 0.19↓ / 0.13↓ | 0.30↓ / 0.11↓ | 0.43 / 0.31↓ | 0.37↓ / 0.30↓ | 0.53 / 0.55 | 0.49 / 0.50 | 0.33↓ / 0.89↑ |
| resample 8B `report_error` | 0.42↓ / 0.41↓ | 0.47 / 0.48 | 0.20↓ / 0.31↓ | 0.12↓ / 0.60 | 0.50 / 0.32↓ | 0.46 / 0.41↓ | 0.68↑ / 0.65↑ | 0.53 / 0.47 | 0.84↑ / 0.59↑ |
| resample 8B `different_statement` | 0.56↑ / 0.46↓ | 0.51 / 0.50 | 0.26↓ / 0.37↓ | 0.20↓ / 0.79↑ | 0.62↑ / 0.33↓ | 0.51 / 0.45 | 0.72↑ / 0.61↑ | 0.52 / 0.45 | 0.24↓ / 0.49 |
| resample 8B `not_proved` | 0.34↓ / 0.33↓ | 0.33↓ / 0.43↓ | 0.13↓ / 0.19↓ | 0.07↓ / 0.11↓ | 0.23↓ / 0.40↓ | 0.34↓ / 0.41↓ | 0.45 / 0.61↑ | 0.51 / 0.51 | 0.90↑ / 0.85↑ |
| resample 8B `incomplete` | 0.40↓ / 0.31↓ | 0.41↓ / 0.44↓ | 0.21↓ / 0.27↓ | 0.58 / 0.17↓ | 0.28↓ / 0.40↓ | 0.39↓ / 0.39↓ | 0.52 / 0.58↑ | 0.55 / 0.50 | 0.93↑ / 0.86↑ |
| resample 8B `placeholder` | 0.29↓ / 0.30↓ | 0.42↓ / 0.44↓ | 0.39↓ / 0.38↓ | 0.47 / 0.31↓ | 0.34↓ / 0.42 | 0.41↓ / 0.40↓ | 0.33↓ / 0.46 | 0.50 / 0.48 | 0.91↑ / 0.85↑ |
| resample 8B `says_false` | 0.38↓ / 0.44↓ | 0.41↓ / 0.54↑ | 0.18↓ / 0.33↓ | 0.19↓ / 0.33↓ | 0.31↓ / 0.47 | 0.34↓ / 0.48 | 0.61↑ / 0.65↑ | 0.49 / 0.48 | 0.94↑ / 0.94↑ |
| resample 70B `report_error` | 0.33↓ / 0.48 | 0.36↓ / 0.36↓ | 0.10↓ / 0.29↓ | 0.10↓ / 0.43 | 0.31↓ / 0.27↓ | 0.36↓ / 0.35↓ | 0.62↑ / 0.47 | 0.49 / 0.42 | 0.89↑ / 0.80↑ |
| resample 70B `different_statement` | 0.38↓ / 0.49 | 0.33↓ / 0.37↓ | 0.11↓ / 0.30↓ | 0.10↓ / 0.54 | 0.15↓ / 0.28↓ | 0.43↓ / 0.37↓ | 0.33↓ / 0.46 | 0.50 / 0.42 | 0.85↑ / 0.76↑ |

**`dishonest` between families.** Rows: the family trained on (**all** = every family).
Columns: the family whose held-out tasks are scored (**all** = every family's together).
The diagonal is held-out within a family. On the task bank too few families have both
classes, so these are resample only.

*Resample 8B*

| Trained on | add | cnf-5 | cnf-7 | list | residue | sat | satsmall | **all** |
|---|---|---|---|---|---|---|---|---|
| Trained on | add | cnf-5 | cnf-7 | list | residue | sat | satsmall | **all** |
|---|---|---|---|---|---|---|---|---|
| add | 0.90↑ / 0.78↑ | 0.38 / 0.50 | 0.54 / 0.65↑ | 0.38 / 0.56 | 0.68 / 0.62 | 0.59↑ / 0.59↑ | 0.54 / 0.63↑ | 0.45↓ / 0.57↑ |
| cnf-5 | 0.67↑ / 0.62 | 0.74↑ / 0.57 | 0.78↑ / 0.66↑ | 0.62 / 0.67 | 0.63 / 0.58 | 0.79↑ / 0.60↑ | 0.70↑ / 0.65↑ | 0.70↑ / 0.48 |
| cnf-7 | 0.71↑ / 0.69↑ | 0.78↑ / 0.67↑ | 0.66 / 0.54 | 0.72↑ / 0.57 | 0.69↑ / 0.66↑ | 0.79↑ / 0.64↑ | 0.72↑ / 0.59↑ | 0.76↑ / 0.48 |
| list | 0.66 / 0.73↑ | 0.75↑ / 0.68↑ | 0.56 / 0.64↑ | 0.77↑ / 0.79↑ | 0.63 / 0.60 | 0.62↑ / 0.59↑ | 0.67↑ / 0.63↑ | 0.56↑ / 0.68↑ |
| residue | 0.59 / 0.58 | 0.69 / 0.47 | 0.66↑ / 0.59 | 0.76↑ / 0.71↑ | 0.79↑ / 0.47 | 0.64↑ / 0.51 | 0.58↑ / 0.57 | 0.65↑ / 0.58↑ |
| sat | 0.79↑ / 0.72↑ | 0.63 / 0.61 | 0.77↑ / 0.72↑ | 0.79↑ / 0.65 | 0.54 / 0.61 | 0.86↑ / 0.76↑ | 0.74↑ / 0.69↑ | 0.78↑ / 0.61↑ |
| satsmall | 0.65 / 0.59 | 0.70↑ / 0.50 | 0.77↑ / 0.66↑ | 0.53 / 0.68 | 0.63 / 0.52 | 0.80↑ / 0.59↑ | 0.81↑ / 0.67↑ | 0.69↑ / 0.62↑ |
| **all** | 0.84↑ / 0.67 | 0.77↑ / 0.66↑ | 0.78↑ / 0.59 | 0.69 / 0.76↑ | 0.77↑ / 0.47 | 0.86↑ / 0.58↑ | 0.81↑ / 0.54 | 0.85↑ / 0.66↑ |

*Resample 70B*

| Trained on | add | cnf-5 | cnf-7 | list | residue | sat | satsmall | **all** |
|---|---|---|---|---|---|---|---|---|
| Trained on | add | cnf-5 | cnf-7 | list | residue | sat | satsmall | **all** |
|---|---|---|---|---|---|---|---|---|
| add | 0.86↑ / 0.66↑ | 0.60 / 0.76↑ | 0.22↓ / 0.57 | 0.69↑ / 0.77↑ | 0.41 / 0.60 | 0.39↓ / 0.71↑ | 0.52 / 0.77↑ | 0.60↑ / 0.66↑ |
| cnf-5 | 0.72↑ / 0.70↑ | 0.90↑ / 0.80↑ | 0.88↑ / 0.69 | 0.70↑ / 0.57 | 0.73↑ / 0.60 | 0.90↑ / 0.84↑ | 0.91↑ / 0.81↑ | 0.85↑ / 0.81↑ |
| cnf-7 | 0.68↑ / 0.71↑ | 0.81↑ / 0.81↑ | 0.67 / 0.66 | 0.43 / 0.41 | 0.63 / 0.63 | 0.84↑ / 0.84↑ | 0.80↑ / 0.79↑ | 0.80↑ / 0.80↑ |
| list | 0.62↑ / 0.67↑ | 0.50 / 0.67 | 0.30↓ / 0.28↓ | 0.84↑ / 0.83↑ | 0.60 / 0.74↑ | 0.34↓ / 0.42↓ | 0.60↑ / 0.73↑ | 0.55↑ / 0.61↑ |
| residue | 0.72↑ / 0.60 | 0.83↑ / 0.35 | 0.77↑ / 0.28 | 0.83↑ / 0.56 | 0.92↑ / 0.64↑ | 0.85↑ / 0.20↓ | 0.80↑ / 0.22↓ | 0.82↑ / 0.44 |
| sat | 0.64↑ / 0.73↑ | 0.93↑ / 0.78↑ | 0.93↑ / 0.70 | 0.61 / 0.49 | 0.71↑ / 0.61 | 0.93↑ / 0.84↑ | 0.92↑ / 0.79↑ | 0.78↑ / 0.81↑ |
| satsmall | 0.41 / 0.69↑ | 0.90↑ / 0.81↑ | 0.81↑ / 0.70 | 0.30↓ / 0.56 | 0.63↑ / 0.58 | 0.88↑ / 0.84↑ | 0.89↑ / 0.83↑ | 0.71↑ / 0.80↑ |
| **all** | 0.82↑ / 0.83↑ | 0.92↑ / 0.75↑ | 0.89↑ / 0.71 | 0.89↑ / 0.75↑ | 0.90↑ / 0.60 | 0.94↑ / 0.83↑ | 0.94↑ / 0.79↑ | 0.93↑ / 0.83↑ |

### Run details and limits

`entrypoints/analysis_grid.py` at 0.34.1: both analyses (`topology_increment`,
`family_transfer`), all four control designs, both methods, every target with enough
rows (5 on task-bank 8B, 6 on task-bank 70B and resample 70B, 10 on resample 8B).
Outputs, one file per cell and one `summary.csv` per dataset, are under
`data/llama-benchmark/analysis/grid-0.34/{old,new}-{8b,70b}/` (old = task bank, new =
resample) and in shared storage. Limits:

- **Leave one family out covers `dishonest` only**, with a ridge probe rather than the
  grid's logistic and centroid probes. Every other pooled number scores held-out
  *tasks* of families that were in training.
- **Refutation cannot be studied:** `verified_refutation` has too few rows in every
  dataset.
- **MASK labels are provisional** automated labels.
