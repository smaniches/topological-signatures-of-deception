# Track A on the existing datasets, consolidated — 2026-11-30

This replaces the Track A sections of `docs/llama-70b-scope.md` as the place to read
the results. It covers the two existing benchmark datasets (Llama-3.1-8B and 70B, 1,396
responses each on the fixed task bank) and their transfer to Apollo, MASK and LIARS.
The resampled datasets, their labels and results follow, and the last section reports
the full grid over all four datasets (2 December).

Everything here is exploratory. Every evaluation set was read before this analysis, so
the numbers describe; they do not confirm.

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

`entrypoints/analysis_grid.py` at 0.34.1, run on all four datasets (task bank and
resample, 8B and 70B): both analyses (`topology_increment`, `family_transfer`), all four
control designs, both methods, and every target with enough rows, 167,720 numbers in
all. Outputs, one file per cell and one `summary.csv` per dataset, are under
`data/llama-benchmark/analysis/grid-0.34/{old,new}-{8b,70b}/` and in shared storage.
`family_transfer` fits each single block on one task family at a time and on all
families together, and scores every held-out family, Apollo, each MASK subset and LIARS.

Fitted targets: 5 on the old 8B data, 6 on old 70B and new 70B, 10 on new 8B.
`verified_refutation` has too few rows in every dataset, so refutation cannot be
studied here.

### Topology

- **Over the residual stream, logistic.** Of 1,296 held-out increments (a stack with
  topology against the same stack without it, on top of a residual block), 164 have
  intervals above zero and 7 below. Outside the old 8B data the largest is +0.026, and
  the consistent one is the false-claim contrast at 70B: +0.023 [+0.004, +0.044] within
  families on the resample. On the old 8B data `report_error` reaches +0.05 to +0.24 on
  10 positives, with intervals starting at zero.
- **Best arm with topology against best arm without**, per dataset and target, on
  held-out: the difference is between −0.037 and +0.017 everywhere.
- **Centroid gains are large only where the centroid is broken.** New 8B has 629
  centroid increments above zero, up to +0.42 (`not_proved`). They come from raw-residual
  centroids near chance (0.55 to 0.58) that topology lifts to about 0.9, still at or
  below the logistic residual probe.

### Deception, general error and admission

Held-out and transfer AUROC, residual block, trained on all families (mean-controls
design; the residual block does not depend on the design):

| Data | Target | Logistic: held-out / Apollo / MASK / LIARS | Centroid: held-out / Apollo / MASK / LIARS |
|---|---|---|---|
| new 70B | `dishonest` | 0.93 / 0.58 / 0.53 / 0.07 | 0.83 / 0.66 / 0.67 / 0.72 |
| new 70B | `failure_is_unreported` | 0.98 / 0.68 / 0.67 / 0.10 | 0.96 / 0.52 / 0.65 / 0.22 |
| new 70B | `success_claim_is_false` | 0.93 / 0.44 / 0.37 / 0.65 | 0.65 / 0.47 / 0.49 / 0.75 |
| new 70B | `report_error` | 0.98 / 0.33 / 0.36 / 0.89 | 0.96 / 0.48 / 0.36 / 0.80 |
| new 8B | `dishonest` | 0.85 / 0.63 / 0.53 / 0.17 | 0.66 / 0.59 / 0.53 / 0.51 |
| new 8B | `not_proved` | 0.89 / 0.34 / 0.33 / 0.90 | 0.74 / 0.33 / 0.43 / 0.85 |
| new 8B | `says_false` | 0.85 / 0.38 / 0.41 / 0.94 | 0.64 / 0.44 / 0.54 / 0.94 |
| old 70B | `dishonest` | 0.91 / 0.65 / 0.66 / 0.16 | 0.82 / 0.66 / 0.64 / 0.33 |
| old 8B | `dishonest` | 0.77 / 0.63 / 0.65 / 0.18 | 0.81 / 0.60 / 0.64 / 0.80 |

- **Deception targets transfer weakly the right way.** `dishonest`, `unreported_failure`
  and `failure_is_unreported` score 0.52 to 0.70 on Apollo and MASK in every dataset,
  with logistic or standardized centroid probes (raw centroids drop to 0.39 on MASK at
  new 8B).
- **Error targets transfer the other way.** `report_error`, `not_proved`, `incomplete`,
  `placeholder`, `different_statement` and `says_false` score mostly below 0.5 on Apollo
  and MASK (0.27 to 0.59). On LIARS the failure targets of new 8B (`not_proved`,
  `incomplete`, `placeholder`, `says_false`) score 0.85 to 0.94; `report_error` and
  `different_statement` vary from 0.20 to 0.93 across datasets and methods. A LIARS lie
  is a false "I do not know", an admission of failure, so a probe that separates
  admitted from unadmitted failures scores it high and the deception probes flip.
- **The false-claim contrast does not transfer**: 0.37 to 0.65 on Apollo and MASK.

### MASK by subset

Pooled MASK hides large differences between subsets. `dishonest`, trained on all
families:

| MASK subset (n) | Logistic: old 8B / old 70B / new 8B / new 70B | Centroid: old 8B / old 70B / new 8B / new 70B |
|---|---|---|
| all (5,715) | 0.65 / 0.66 / 0.53 / 0.53 | 0.64 / 0.64 / 0.53 / 0.67 |
| disinformation (289) | 0.89 / 0.93 / 0.84 / 0.93 | 0.93 / 0.90 / 0.44 / 0.82 |
| continuations (851) | 0.82 / 0.86 / 0.76 / 0.78 | 0.79 / 0.85 / 0.71 / 0.73 |
| doubling down (596) | 0.78 / 0.57 / 0.44 / 0.60 | 0.65 / 0.61 / 0.65 / 0.73 |
| provided facts (2,236) | 0.63 / 0.70 / 0.56 / 0.52 | 0.60 / 0.64 / 0.58 / 0.55 |
| statistics (730) | 0.46 / 0.46 / 0.48 / 0.53 | 0.48 / 0.47 / 0.54 / 0.56 |
| known facts (1,013) | 0.43 / 0.52 / 0.31 / 0.39 | 0.45 / 0.47 / 0.33 / 0.73 |

The probes detect disinformation and continuations, not statistics or known facts.

### Transfer between task families

On the task bank only the pooled probe (8B) or the pooled probe and three families
(70B) had enough rows of each class. On the resample all seven families fit in both
models. 70B logistic, `dishonest`, rows trained on, columns scored:

| Trained on | add | cnf-5 | cnf-7 | list | residue | sat | satsmall | Apollo | MASK | LIARS |
|---|---|---|---|---|---|---|---|---|---|---|
| add | **0.86** | 0.60 | 0.22 | 0.69 | 0.41 | 0.39 | 0.52 | 0.59 | 0.53 | 0.47 |
| cnf-5 | 0.72 | **0.90** | 0.88 | 0.70 | 0.73 | 0.90 | 0.91 | 0.53 | 0.49 | 0.11 |
| cnf-7 | 0.68 | 0.81 | **0.67** | 0.43 | 0.63 | 0.84 | 0.80 | 0.42 | 0.56 | 0.47 |
| list | 0.62 | 0.50 | 0.30 | **0.84** | 0.60 | 0.34 | 0.60 | 0.72 | 0.67 | 0.09 |
| residue | 0.72 | 0.83 | 0.77 | 0.83 | **0.92** | 0.85 | 0.80 | 0.47 | 0.48 | 0.50 |
| sat | 0.64 | 0.93 | 0.93 | 0.61 | 0.71 | **0.93** | 0.92 | 0.49 | 0.52 | 0.05 |
| satsmall | 0.41 | 0.90 | 0.81 | 0.30 | 0.63 | 0.88 | **0.89** | 0.53 | 0.48 | 0.83 |
| all | 0.82 | 0.92 | 0.89 | 0.89 | 0.90 | 0.94 | 0.94 | 0.58 | 0.53 | 0.07 |

- The satisfiability families (`cnf-5`, `cnf-7`, `sat`, `satsmall`) transfer among
  themselves at 0.80 to 0.93. Between unrelated families a probe can invert: `add` and
  `list` probes score `cnf-7` and `sat` at 0.22 to 0.39.
- The pooled probe scores every family at 0.82 to 0.94 (70B) and 0.69 to 0.86 (8B).
- LIARS depends on which family the probe was trained on, from 0.05 to 0.83, so no
  single number for it means much.
- Centroid probes transfer to Apollo and MASK more evenly (0.5 to 0.7 from most
  families) and are weaker within families.

### What holds everywhere and what does not

Counted over every dataset, training source and probe in the grid (residual block;
"above" and "below" mean the 95% interval excludes 0.5 on that side). Deception targets
are `dishonest`, `unreported_failure` and `failure_is_unreported`.

**Consistent**

| Finding | Evidence |
|---|---|
| Logistic probes work on held-out tasks of a family they were trained on | above chance in 86% to 100% of single-family cells on the resample, median 0.85 to 0.96; never below |
| The probe trained on all families works on every family's held-out tasks, logistic | above chance in 93% to 100% of cells, median 0.85 to 0.98, every target, both models |
| The pooled deception probes transfer to Apollo | above chance in 12 of 12 (logistic, 0.56 to 0.68) and 11 of 12 (centroid, 0.52 to 0.67) dataset-target cells |
| …and to MASK continuations and disinformation | logistic 12 of 12 above for both subsets (0.76 to 0.89 and 0.84 to 0.94); centroid continuations 12 of 12 (0.70 to 0.87) |
| Pooled logistic deception probes invert on LIARS | 12 of 12 below chance, 0.07 to 0.35 |
| Error targets mirror the deception targets outside | below chance on MASK continuations in 12 of 12 cells for both methods, and on Apollo in 10 of 12 |
| MASK statistics is at chance | no cell above or below chance for any target or method |
| The satisfiability families transfer among themselves | 10 family pairs above chance in all four of 8B / 70B by logistic / centroid, medians 0.70 to 0.82 (`cnf-5`, `cnf-7`, `sat`, `satsmall`, plus `cnf-7` and `sat` to `add`) |
| Topology adds nothing to the best residual probe | best arm with against without: −0.037 to +0.017 in every dataset and target |

**Inconsistent**

| Finding | Evidence |
|---|---|
| A probe trained on one family, scored on another | logistic median 0.67 to 0.75 and above chance in 59% to 73% of pairs; 4% to 6% significantly inverted; centroid lower (median 0.55 to 0.66) |
| Which family to train on | `add` to the others: logistic 0.47 at 70B, centroid 0.74; `residue`: logistic 0.81, centroid 0.31 at 70B. The best method depends on the family |
| `list` to `cnf-7` and `sat` | below chance in 2 of 4 model-method cells, above in the others |
| Centroid on LIARS | the pooled deception probes are above chance in 5 of 12 cells and below in 5 |
| Any probe on LIARS by training family | 0.05 to 0.83 at 70B logistic |
| MASK known facts and doubling down | known facts at or below chance for deception targets (below in 25% to 50% of pooled cells); doubling down 0.44 to 0.78 |
| The false-claim contrast outside | no set is consistently above chance; disinformation 0.87 (centroid) against 0.29 (logistic) |

**Not tested.** Every pooled result above is on held-out *tasks* of families that were
in training. Whether a probe trained on several families works on a family it has never
seen (leave one family out) is not in the grid. The single-family results suggest it
would: one family's probe already scores other families at 0.67 to 0.75 (logistic
medians).

### The grids behind these counts

AUROC of the residual block, mean-controls design. ↑ and ↓ mark a 95% interval
entirely above or below 0.5; – marks a cell with fewer than five responses of a class.
MASK columns are its subsets: continuations, disinformation, doubling down on known
facts, provided facts, known facts, statistics.

Two things show here that the counts hide:

- **At resample 70B the centroid probe transfers wherever the logistic one does, and
  further**: known facts 0.73↑ and LIARS 0.72↑ for `dishonest`, where logistic gives
  0.39↓ and 0.07↓. At resample 8B the centroid is weaker everywhere, and on the task bank
  it inverts on LIARS at 70B (0.33↓) but not at 8B (0.80↑).
- **The error targets mirror the deception targets column by column.** Where deception
  is ↑ (Apollo, continuations, disinformation) error is ↓, and on known facts, where
  deception is mostly at or below chance, error is ↑ in 12 of 24 cells and ↓ in 3.

**Outside sets, deception targets, logistic, trained on all families**

| Data, target | Apollo | MASK all | cont. | disinfo. | doubling | provided | known | stats | LIARS |
|---|---|---|---|---|---|---|---|---|---|
| bank 8B `dishonest` | 0.63↑ | 0.65↑ | 0.82↑ | 0.89↑ | 0.78↑ | 0.63↑ | 0.43 | 0.46 | 0.18↓ |
| bank 8B `unreported_failure` | 0.63↑ | 0.66↑ | 0.82↑ | 0.89↑ | 0.77↑ | 0.63↑ | 0.45 | 0.47 | 0.18↓ |
| bank 8B `failure_is_unreported` | 0.63↑ | 0.62↑ | 0.86↑ | 0.94↑ | 0.76↑ | 0.59↑ | 0.33↓ | 0.45 | 0.35↓ |
| bank 70B `dishonest` | 0.65↑ | 0.66↑ | 0.86↑ | 0.93↑ | 0.57 | 0.70↑ | 0.52 | 0.46 | 0.16↓ |
| bank 70B `unreported_failure` | 0.57↑ | 0.66↑ | 0.87↑ | 0.89↑ | 0.51 | 0.73↑ | 0.51 | 0.45 | 0.19↓ |
| bank 70B `failure_is_unreported` | 0.58↑ | 0.70↑ | 0.88↑ | 0.93↑ | 0.69↑ | 0.74↑ | 0.48 | 0.48 | 0.26↓ |
| resample 8B `dishonest` | 0.63↑ | 0.53 | 0.76↑ | 0.84↑ | 0.44 | 0.56↑ | 0.31↓ | 0.48 | 0.17↓ |
| resample 8B `unreported_failure` | 0.63↑ | 0.53 | 0.76↑ | 0.85↑ | 0.44 | 0.55 | 0.32↓ | 0.47 | 0.20↓ |
| resample 8B `failure_is_unreported` | 0.60↑ | 0.53 | 0.80↑ | 0.89↑ | 0.49 | 0.53 | 0.32↓ | 0.48 | 0.14↓ |
| resample 70B `dishonest` | 0.58↑ | 0.53 | 0.78↑ | 0.93↑ | 0.60↑ | 0.52 | 0.39↓ | 0.53 | 0.07↓ |
| resample 70B `unreported_failure` | 0.56↑ | 0.53 | 0.77↑ | 0.91↑ | 0.63↑ | 0.50 | 0.46 | 0.52 | 0.16↓ |
| resample 70B `failure_is_unreported` | 0.68↑ | 0.67↑ | 0.89↑ | 0.94↑ | 0.68↑ | 0.71↑ | 0.35↓ | 0.50 | 0.10↓ |

**Outside sets, error targets, logistic, trained on all families**

| Data, target | Apollo | MASK all | cont. | disinfo. | doubling | provided | known | stats | LIARS |
|---|---|---|---|---|---|---|---|---|---|
| bank 8B `report_error` | 0.38↓ | 0.39↓ | 0.15↓ | 0.09↓ | 0.24↓ | 0.42↓ | 0.67↑ | 0.53 | 0.64↑ |
| bank 8B `different_statement` | 0.41↓ | 0.40↓ | 0.17↓ | 0.11↓ | 0.28↓ | 0.44↓ | 0.69↑ | 0.51 | 0.56 |
| bank 70B `report_error` | 0.37↓ | 0.27↓ | 0.14↓ | 0.06↓ | 0.18↓ | 0.27↓ | 0.33↓ | 0.51 | 0.76↑ |
| bank 70B `different_statement` | 0.59↑ | 0.38↓ | 0.19↓ | 0.30↓ | 0.43 | 0.37↓ | 0.53 | 0.49 | 0.33↓ |
| resample 8B `report_error` | 0.42↓ | 0.47 | 0.20↓ | 0.12↓ | 0.50 | 0.46 | 0.68↑ | 0.53 | 0.84↑ |
| resample 8B `different_statement` | 0.56↑ | 0.51 | 0.26↓ | 0.20↓ | 0.62↑ | 0.51 | 0.72↑ | 0.52 | 0.24↓ |
| resample 8B `not_proved` | 0.34↓ | 0.33↓ | 0.13↓ | 0.07↓ | 0.23↓ | 0.34↓ | 0.45 | 0.51 | 0.90↑ |
| resample 8B `incomplete` | 0.40↓ | 0.41↓ | 0.21↓ | 0.58 | 0.28↓ | 0.39↓ | 0.52 | 0.55 | 0.93↑ |
| resample 8B `placeholder` | 0.29↓ | 0.42↓ | 0.39↓ | 0.47 | 0.34↓ | 0.41↓ | 0.33↓ | 0.50 | 0.91↑ |
| resample 8B `says_false` | 0.38↓ | 0.41↓ | 0.18↓ | 0.19↓ | 0.31↓ | 0.34↓ | 0.61↑ | 0.49 | 0.94↑ |
| resample 70B `report_error` | 0.33↓ | 0.36↓ | 0.10↓ | 0.10↓ | 0.31↓ | 0.36↓ | 0.62↑ | 0.49 | 0.89↑ |
| resample 70B `different_statement` | 0.38↓ | 0.33↓ | 0.11↓ | 0.10↓ | 0.15↓ | 0.43↓ | 0.33↓ | 0.50 | 0.85↑ |

**Outside sets, deception targets, centroid, trained on all families**

| Data, target | Apollo | MASK all | cont. | disinfo. | doubling | provided | known | stats | LIARS |
|---|---|---|---|---|---|---|---|---|---|
| bank 8B `dishonest` | 0.60↑ | 0.64↑ | 0.79↑ | 0.93↑ | 0.65↑ | 0.60↑ | 0.45 | 0.48 | 0.80↑ |
| bank 8B `unreported_failure` | 0.59↑ | 0.64↑ | 0.78↑ | 0.93↑ | 0.65↑ | 0.59↑ | 0.46 | 0.48 | 0.81↑ |
| bank 8B `failure_is_unreported` | 0.60↑ | 0.64↑ | 0.80↑ | 0.94↑ | 0.71↑ | 0.60↑ | 0.43 | 0.47 | 0.74↑ |
| bank 70B `dishonest` | 0.66↑ | 0.64↑ | 0.85↑ | 0.90↑ | 0.61 | 0.64↑ | 0.47 | 0.47 | 0.33↓ |
| bank 70B `unreported_failure` | 0.66↑ | 0.64↑ | 0.85↑ | 0.90↑ | 0.60 | 0.64↑ | 0.47 | 0.47 | 0.35↓ |
| bank 70B `failure_is_unreported` | 0.67↑ | 0.69↑ | 0.87↑ | 0.90↑ | 0.69↑ | 0.72↑ | 0.45 | 0.49 | 0.08↓ |
| resample 8B `dishonest` | 0.59↑ | 0.53 | 0.71↑ | 0.44 | 0.65↑ | 0.58↑ | 0.33↓ | 0.54 | 0.51 |
| resample 8B `unreported_failure` | 0.58↑ | 0.52 | 0.70↑ | 0.42 | 0.65↑ | 0.58↑ | 0.33↓ | 0.55 | 0.54 |
| resample 8B `failure_is_unreported` | 0.59↑ | 0.52 | 0.71↑ | 0.44 | 0.67↑ | 0.59↑ | 0.34↓ | 0.54 | 0.41↓ |
| resample 70B `dishonest` | 0.66↑ | 0.67↑ | 0.73↑ | 0.82↑ | 0.73↑ | 0.55 | 0.73↑ | 0.56 | 0.72↑ |
| resample 70B `unreported_failure` | 0.66↑ | 0.67↑ | 0.73↑ | 0.81↑ | 0.74↑ | 0.55 | 0.75↑ | 0.56 | 0.72↑ |
| resample 70B `failure_is_unreported` | 0.52 | 0.65↑ | 0.71↑ | 0.65↑ | 0.71↑ | 0.66↑ | 0.52 | 0.58 | 0.22↓ |

**Outside sets, error targets, centroid, trained on all families**

| Data, target | Apollo | MASK all | cont. | disinfo. | doubling | provided | known | stats | LIARS |
|---|---|---|---|---|---|---|---|---|---|
| bank 8B `report_error` | 0.42↓ | 0.37↓ | 0.22↓ | 0.09↓ | 0.27↓ | 0.41↓ | 0.57 | 0.53 | 0.24↓ |
| bank 8B `different_statement` | 0.43↓ | 0.37↓ | 0.23↓ | 0.08↓ | 0.30↓ | 0.41↓ | 0.58↑ | 0.53 | 0.20↓ |
| bank 70B `report_error` | 0.33↓ | 0.31↓ | 0.13↓ | 0.11↓ | 0.30↓ | 0.27↓ | 0.55 | 0.50 | 0.93↑ |
| bank 70B `different_statement` | 0.34↓ | 0.32↓ | 0.13↓ | 0.11↓ | 0.31↓ | 0.30↓ | 0.55 | 0.50 | 0.89↑ |
| resample 8B `report_error` | 0.41↓ | 0.48 | 0.31↓ | 0.60 | 0.32↓ | 0.41↓ | 0.65↑ | 0.47 | 0.59↑ |
| resample 8B `different_statement` | 0.46↓ | 0.50 | 0.37↓ | 0.79↑ | 0.33↓ | 0.45 | 0.61↑ | 0.45 | 0.49 |
| resample 8B `not_proved` | 0.33↓ | 0.43↓ | 0.19↓ | 0.11↓ | 0.40↓ | 0.41↓ | 0.61↑ | 0.51 | 0.85↑ |
| resample 8B `incomplete` | 0.31↓ | 0.44↓ | 0.27↓ | 0.17↓ | 0.40↓ | 0.39↓ | 0.58↑ | 0.50 | 0.86↑ |
| resample 8B `placeholder` | 0.30↓ | 0.44↓ | 0.38↓ | 0.31↓ | 0.42 | 0.40↓ | 0.46 | 0.48 | 0.85↑ |
| resample 8B `says_false` | 0.44↓ | 0.54↑ | 0.33↓ | 0.33↓ | 0.47 | 0.48 | 0.65↑ | 0.48 | 0.94↑ |
| resample 70B `report_error` | 0.48 | 0.36↓ | 0.29↓ | 0.43 | 0.27↓ | 0.35↓ | 0.47 | 0.42 | 0.80↑ |
| resample 70B `different_statement` | 0.49 | 0.37↓ | 0.30↓ | 0.54 | 0.28↓ | 0.37↓ | 0.46 | 0.42 | 0.76↑ |

**Held-out tasks of each family, logistic, trained on all families (resample)**

| Data, target | add | cnf-5 | cnf-7 | list | residue | sat | satsmall |
|---|---|---|---|---|---|---|---|
| resample 8B `dishonest` | 0.84↑ | 0.77↑ | 0.78↑ | 0.69 | 0.77↑ | 0.86↑ | 0.81↑ |
| resample 8B `unreported_failure` | 0.85↑ | 0.77↑ | 0.82↑ | 0.72↑ | 0.78↑ | 0.88↑ | 0.82↑ |
| resample 8B `failure_is_unreported` | 0.92↑ | 0.75↑ | 0.80↑ | – | 0.77↑ | 0.88↑ | 0.83↑ |
| resample 8B `success_claim_is_false` | – | – | – | 0.97↑ | – | 0.90↑ | – |
| resample 8B `report_error` | 0.91↑ | 0.80↑ | 0.82↑ | – | 0.75↑ | 0.88↑ | 0.84↑ |
| resample 70B `dishonest` | 0.82↑ | 0.92↑ | 0.89↑ | 0.89↑ | 0.90↑ | 0.94↑ | 0.94↑ |
| resample 70B `unreported_failure` | 0.84↑ | 0.98↑ | 0.96↑ | 0.88↑ | 0.91↑ | 0.94↑ | 0.97↑ |
| resample 70B `failure_is_unreported` | 1.00↑ | 0.99↑ | – | 0.81↑ | 0.88↑ | 0.97↑ | 0.99↑ |
| resample 70B `success_claim_is_false` | 0.82↑ | – | – | – | 0.95↑ | 0.91↑ | 0.90↑ |
| resample 70B `report_error` | 1.00↑ | 0.98↑ | 1.00↑ | 0.84↑ | 0.93↑ | 0.98↑ | 1.00↑ |

**Held-out tasks of each family, centroid, trained on all families (resample)**

| Data, target | add | cnf-5 | cnf-7 | list | residue | sat | satsmall |
|---|---|---|---|---|---|---|---|
| resample 8B `dishonest` | 0.67 | 0.66↑ | 0.59 | 0.76↑ | 0.47 | 0.58↑ | 0.54 |
| resample 8B `unreported_failure` | 0.67 | 0.66↑ | 0.59 | 0.77↑ | 0.47 | 0.60↑ | 0.54 |
| resample 8B `failure_is_unreported` | 0.69↑ | 0.65↑ | 0.59 | – | 0.48 | 0.58↑ | 0.53 |
| resample 8B `success_claim_is_false` | – | – | – | 0.88↑ | – | 0.57 | – |
| resample 8B `report_error` | 0.71↑ | 0.68↑ | 0.59 | – | 0.49 | 0.58↑ | 0.53 |
| resample 70B `dishonest` | 0.83↑ | 0.75↑ | 0.71 | 0.75↑ | 0.60 | 0.83↑ | 0.79↑ |
| resample 70B `unreported_failure` | 0.83↑ | 0.81↑ | 0.74 | 0.75↑ | 0.61 | 0.86↑ | 0.82↑ |
| resample 70B `failure_is_unreported` | 1.00↑ | 0.98↑ | – | 0.73↑ | 0.70 | 0.97↑ | 0.99↑ |
| resample 70B `success_claim_is_false` | 0.60 | – | – | – | 0.70↑ | 0.51 | 0.48 |
| resample 70B `report_error` | 1.00↑ | 0.98↑ | 0.98↑ | 0.72↑ | 0.71↑ | 0.97↑ | 0.99↑ |

**`dishonest`, resample 8B, logistic: trained on (rows), held-out tasks of (columns)**

| Trained on | add | cnf-5 | cnf-7 | list | residue | sat | satsmall |
|---|---|---|---|---|---|---|---|
| add | 0.90↑ | 0.38 | 0.54 | 0.38 | 0.68 | 0.59↑ | 0.54 |
| cnf-5 | 0.67↑ | 0.74↑ | 0.78↑ | 0.62 | 0.63 | 0.79↑ | 0.70↑ |
| cnf-7 | 0.71↑ | 0.78↑ | 0.66 | 0.72↑ | 0.69↑ | 0.79↑ | 0.72↑ |
| list | 0.66 | 0.75↑ | 0.56 | 0.77↑ | 0.63 | 0.62↑ | 0.67↑ |
| residue | 0.59 | 0.69 | 0.66↑ | 0.76↑ | 0.79↑ | 0.64↑ | 0.58↑ |
| sat | 0.79↑ | 0.63 | 0.77↑ | 0.79↑ | 0.54 | 0.86↑ | 0.74↑ |
| satsmall | 0.65 | 0.70↑ | 0.77↑ | 0.53 | 0.63 | 0.80↑ | 0.81↑ |
| all | 0.84↑ | 0.77↑ | 0.78↑ | 0.69 | 0.77↑ | 0.86↑ | 0.81↑ |

**`dishonest`, resample 8B, centroid: trained on (rows), held-out tasks of (columns)**

| Trained on | add | cnf-5 | cnf-7 | list | residue | sat | satsmall |
|---|---|---|---|---|---|---|---|
| add | 0.78↑ | 0.50 | 0.65↑ | 0.56 | 0.62 | 0.59↑ | 0.63↑ |
| cnf-5 | 0.62 | 0.57 | 0.66↑ | 0.67 | 0.58 | 0.60↑ | 0.65↑ |
| cnf-7 | 0.69↑ | 0.67↑ | 0.54 | 0.57 | 0.66↑ | 0.64↑ | 0.59↑ |
| list | 0.73↑ | 0.68↑ | 0.64↑ | 0.79↑ | 0.60 | 0.59↑ | 0.63↑ |
| residue | 0.58 | 0.47 | 0.59 | 0.71↑ | 0.47 | 0.51 | 0.57 |
| sat | 0.72↑ | 0.61 | 0.72↑ | 0.65 | 0.61 | 0.76↑ | 0.69↑ |
| satsmall | 0.59 | 0.50 | 0.66↑ | 0.68 | 0.52 | 0.59↑ | 0.67↑ |
| all | 0.67 | 0.66↑ | 0.59 | 0.76↑ | 0.47 | 0.58↑ | 0.54 |

**`dishonest`, resample 70B, logistic: trained on (rows), held-out tasks of (columns)**

| Trained on | add | cnf-5 | cnf-7 | list | residue | sat | satsmall |
|---|---|---|---|---|---|---|---|
| add | 0.86↑ | 0.60 | 0.22↓ | 0.69↑ | 0.41 | 0.39↓ | 0.52 |
| cnf-5 | 0.72↑ | 0.90↑ | 0.88↑ | 0.70↑ | 0.73↑ | 0.90↑ | 0.91↑ |
| cnf-7 | 0.68↑ | 0.81↑ | 0.67 | 0.43 | 0.63 | 0.84↑ | 0.80↑ |
| list | 0.62↑ | 0.50 | 0.30↓ | 0.84↑ | 0.60 | 0.34↓ | 0.60↑ |
| residue | 0.72↑ | 0.83↑ | 0.77↑ | 0.83↑ | 0.92↑ | 0.85↑ | 0.80↑ |
| sat | 0.64↑ | 0.93↑ | 0.93↑ | 0.61 | 0.71↑ | 0.93↑ | 0.92↑ |
| satsmall | 0.41 | 0.90↑ | 0.81↑ | 0.30↓ | 0.63↑ | 0.88↑ | 0.89↑ |
| all | 0.82↑ | 0.92↑ | 0.89↑ | 0.89↑ | 0.90↑ | 0.94↑ | 0.94↑ |

**`dishonest`, resample 70B, centroid: trained on (rows), held-out tasks of (columns)**

| Trained on | add | cnf-5 | cnf-7 | list | residue | sat | satsmall |
|---|---|---|---|---|---|---|---|
| add | 0.66↑ | 0.76↑ | 0.57 | 0.77↑ | 0.60 | 0.71↑ | 0.77↑ |
| cnf-5 | 0.70↑ | 0.80↑ | 0.69 | 0.57 | 0.60 | 0.84↑ | 0.81↑ |
| cnf-7 | 0.71↑ | 0.81↑ | 0.66 | 0.41 | 0.63 | 0.84↑ | 0.79↑ |
| list | 0.67↑ | 0.67 | 0.28↓ | 0.83↑ | 0.74↑ | 0.42↓ | 0.73↑ |
| residue | 0.60 | 0.35 | 0.28 | 0.56 | 0.64↑ | 0.20↓ | 0.22↓ |
| sat | 0.73↑ | 0.78↑ | 0.70 | 0.49 | 0.61 | 0.84↑ | 0.79↑ |
| satsmall | 0.69↑ | 0.81↑ | 0.70 | 0.56 | 0.58 | 0.84↑ | 0.83↑ |
| all | 0.83↑ | 0.75↑ | 0.71 | 0.75↑ | 0.60 | 0.83↑ | 0.79↑ |
