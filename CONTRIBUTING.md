# Working agreement

Two people, twelve weeks, one shared claim to defend at the end. These rules exist so that
in December every number in the report can be traced to a commit and a run.

## Branch and review

Work on a branch named `<initials>/<topic>`, for example `ae/track-a-head-selection`. Open
a pull request into `main`; `main` is never committed to directly. `make check` (ruff plus
the unit suite) must pass before review. Reviews come back within 48 hours on weekdays.

Small pull requests get reviewed properly; a 2,000-line one gets approved without being
read, which helps nobody.

## Every number carries its provenance

A number in a Slack message, a note or a figure carries four things: the commit hash, the
seed, the split hash, and an interval over prompts. `provenance.RunManifest` produces the
first three and `evaluation.credibility` produces the fourth. A number without a named
validation method is not a result; this is a policy, not an oversight.

If the working tree is dirty when a script runs, its manifest records `<commit>-dirty` and
the script says the run is exploratory. Commit, re-run, then cite.

## The fit boundary

Everything learned is fitted inside the training boundary. That includes scalers, feature selection and head selection. Calibration thresholds use
the independent Alpaca controls; none uses evaluation labels. The three rules
that catch almost every leak in this project:

1. head ranking, scaling and count selection are fitted within grouped training folds;
2. direct linear augmentation is jointly fitted on training tokens; layer selection may use validation;
3. held-out prompts are scored once per stage, after the analysis code is frozen.

If you are about to write `fit` on an array that includes evaluation rows, stop.

## Controls run with the first number, not after it

The first time a Track A number exists, the simple-feature baselines and standalone
topology permutation null run in the same week. Residualization is excluded from the
protocol. Additional diagnostics require review before being added.
Running the confound battery only when a number looks good is how false positives survive
to publication.

## What goes in git

In: source, tests, configs, scripts, run manifests, notebooks with outputs stripped.

Out: activations, shards, model weights, `.env`, anything with a token in it, and any file
over half a megabyte (pre-commit blocks these). Data lives on the RunPod volume and in
Colab; the manifests carry its content hashes so a corrupt or truncated shard is caught on
read rather than producing a quietly degraded result.

## Code standards

Explicit dtypes. `np.maximum(x, 0.0)` before `np.sqrt` on squared distances. Seeded
generators passed explicitly rather than global state. No Python loop over samples for
computation; loops over layers, heads or candidate models are fine and are commented as
such. Atomic writes for anything another process will read.

Tests assert properties, not just that the code ran: a known value, an invariance, a bound,
a leak that must raise. `tests/test_mtopdiv.py` is the model to copy.

## When you are stuck

Ninety minutes, then post it in the channel. A short week announced in advance is fine; a
silent week is the failure mode this program sees most.

## Using AI assistants

Use them for code, for reading papers, and for debugging. Two conditions: you can explain
every line you commit, and no number goes into the notes unless this repository reproduces
it from scratch.
