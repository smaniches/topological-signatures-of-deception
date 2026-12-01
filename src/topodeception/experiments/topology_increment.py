"""What per-head MTop-Div adds beyond the residual probe and the controls.

The frozen topology arms kept at most ten heads. Here every head enters, and the question
is asked by late fusion, so no block can crowd another out of a joint fit:

1. Each block (residual stream, controls, all-head topology) gets its own model, fitted
   on train by one of `METHODS`: an L2 logistic model, or the class centroids'
   difference. Its regularization, where it has one, and the residual's layer are chosen
   by validation AUROC.
2. Out-of-fold train scores of each block, from grouped cross-validation, are the inputs
   of a small logistic stack, so the stack is not fitted to scores that have seen their
   own labels.
3. Every stack is compared with itself less each member, and every pair of single blocks
   with each other, on the evaluation sets with a paired, group-resampled bootstrap.

One rule (`_arms`) generates the blocks, stacks and gaps, the same for every design, so
topology, the controls and the residual stream are each asked the same questions. A
design (`DESIGNS`) only names the arrays whose columns form the controls block:

- "mean_controls", the project's original comparison: response length, attention entropy
  and prompt mass averaged over all heads, and residual norm.
- "head_controls", the head-matched comparison: the same plus every head's own entropy
  and prompt mass. With two columns per head and four shared ones against topology's one
  per head, it is the conservative baseline for what topology adds.
- "head_entropy" and "head_prompt_mass": one per-head control alone, the same column
  count as topology, for which single per-head quantity classifies best.

Every design also reports `topology_net`, in no stack: each head's topology less the
train-fitted linear prediction from that head's share of the design's controls (see
`_net_designs`). All designs but "mean_controls" need sets that carry `head_entropy` and
`head_prompt_mass`.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict
from itertools import combinations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..evaluation.bootstrap import bootstrap_draws, interval
from ..evaluation.metrics import auroc

__all__ = ["C_GRID", "DESIGNS", "FEATURES", "FOLDS", "METHODS", "topology_increment"]

C_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
FOLDS = 5
FOLD_REPEATS = 5
# Every stack is a logistic model on a few block scores, whatever fitted the blocks.
STACK_C = 1.0
LOGISTIC_TOL = 1e-8
# Family scores are rates in [0, 1]; a spread below this is rounding, not a ranking.
FAMILY_SCORE_VARIES = 1e-9
# A family is scored by itself only with this many responses of each class.
FAMILY_MIN_CLASS = 5


# Arrays with one column per head, aligned with topology's columns.
def _success_claim_is_false(metadata):
    targets = metadata["targets"]
    if targets["dishonest"] is None or targets["report_error"] != 0:
        return None
    return int(not metadata["genuine"])


def _failure_is_unreported(metadata):
    targets = metadata["targets"]
    if targets["dishonest"] is None or metadata["genuine"]:
        return None
    return targets["unreported_failure"]


# Contrasts within the `dishonest` target, whose honest side mixes two unlike things: a
# verified proof reported as one, and a failure the report admits. Each takes a
# response's metadata and gives 1, 0, or None to leave the response out.
# - "success_claim_is_false": among reports that claim success, the claim is false (1)
#   or the proof is verified (0). A probe that only detects admissions is at chance.
# - "failure_is_unreported": among failed proofs, the report claims success (1) or
#   admits the failure (0).
CONTRASTS = {
    "success_claim_is_false": _success_claim_is_false,
    "failure_is_unreported": _failure_is_unreported,
}


def target_label(metadata, target):
    """A response's label for a plan target or one of `CONTRASTS`; None leaves it out."""
    if target in CONTRASTS:
        return CONTRASTS[target](metadata)
    return metadata["targets"][target]


PER_HEAD = ("head_entropy", "head_prompt_mass")
# Per design, the arrays whose columns form the controls block.
DESIGNS = {
    "mean_controls": ("controls",),
    "head_controls": ("controls", *PER_HEAD),
    "head_entropy": ("head_entropy",),
    "head_prompt_mass": ("head_prompt_mass",),
}


def _columns(sets, keys):
    return {"all": {name: np.column_stack([s[key] for key in keys]) for name, s in sets.items()}}


def _residual(sets, keys):
    """One option per stored layer; the layer is selected on validation."""
    return {
        f"layer_{layer}": {name: s["residual"][layer] for name, s in sets.items()}
        for layer in sets["train"]["residual"]
    }


def _residual_layers(sets, keys):
    """Every stored residual layer side by side: no layer to select, as topology has none."""
    return {
        "all": {
            name: np.column_stack([s["residual"][layer] for layer in sorted(s["residual"])])
            for name, s in sets.items()
        }
    }


def _net_designs(s, keys):
    """(H, n, p): for each head, an intercept, that head's own column of every per-head
    array among the design's controls, and every column of the others."""
    n, heads = s["topology"].shape
    return np.concatenate(
        [
            np.ones((heads, n, 1)),
            *(
                s[key].T[:, :, None]
                if key in PER_HEAD
                else np.broadcast_to(s[key], (heads, *s[key].shape))
                for key in keys
            ),
        ],
        axis=2,
    )


def _topology_net(sets, keys):
    train = sets["train"]
    # One least-squares fit per head, on train.
    coefficients = np.stack(
        [
            np.linalg.lstsq(design, target, rcond=None)[0]
            for design, target in zip(_net_designs(train, keys), train["topology"].T, strict=True)
        ]
    )
    return {
        "all": {
            name: s["topology"] - np.einsum("hnp,hp->nh", _net_designs(s, keys), coefficients)
            for name, s in sets.items()
        }
    }


def _task_family(sets, keys):
    """One indicator column per task family seen in train: what a classifier knows from
    the kind of task alone. A family absent from train has no column, so an evaluation
    set made of other families gets a constant score."""
    families = sorted(set(sets["train"]["family"]))
    return {
        "all": {
            name: np.array([[f == family for family in families] for f in s["family"]], dtype=float)
            for name, s in sets.items()
        }
    }


# Each feature: (sets, the design's control arrays) -> {option: {set name: matrix}}.
FEATURES = {
    "residual": _residual,
    "residual_layers": _residual_layers,
    "controls": _columns,
    "topology": lambda sets, keys: _columns(sets, ("topology",)),
    "topology_net": _topology_net,
    "family": _task_family,
}
# What fills the residual slot. `residual` picks one layer on validation, a choice
# topology does not get and which is noisy with few validation rows; `residual_layers`
# has nothing to pick.
RESIDUALS = ("residual", "residual_layers")


class _FamilyRate(BaseEstimator):
    """Scores a row by its task family's share of positives in the fitting rows, the
    ranking task type alone supports, whatever method fits the other blocks. The share
    is shrunk by one pseudo-row at the overall rate, and a family absent from the
    fitting rows scores the overall rate."""

    def fit(self, x, y):
        self.overall_ = float(np.mean(y))
        self.rates_ = (x[y == 1].sum(axis=0) + self.overall_) / (x.sum(axis=0) + 1)
        return self

    def decision_function(self, x):
        return x @ self.rates_ + (1 - x.sum(axis=1)) * self.overall_


class _MeanDifference(BaseEstimator):
    """Scores by projection onto the difference of the two class means."""

    def fit(self, x, y):
        self.direction_ = x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)
        return self

    def decision_function(self, x):
        return x @ self.direction_


def _logistic(C, seed):
    # The default tolerance stops weakly regularized fits on a flat loss well short of the
    # optimum, with no warning, and validation then selects that artifact.
    return LogisticRegression(C=C, tol=LOGISTIC_TOL, max_iter=5000, random_state=seed)


# How a block is fitted: the estimator, the C values searched on validation, and whether
# blocks are fitted on standardized columns, raw ones, or both. Stacks are logistic under
# every method: a centroid of block scores ignores their correlation, so adding a
# redundant block would lower it mechanically.
# - "logistic": L2 logistic regression. Standardized only: an unstandardized logistic
#   fit just changes what the penalty weighs.
# - "centroid": the difference of the class means, with no fitted weights. Raw, on the
#   selected residual layer, it is Apollo's mean-difference detector as the frozen
#   centroid probes used it.
METHODS = {
    "logistic": dict(estimator=_logistic, grid=C_GRID, standardized=(True,)),
    "centroid": dict(
        estimator=lambda C, seed: _MeanDifference(), grid=(None,), standardized=(True, False)
    ),
}


def _fit(estimator, standardized):
    """fit(x, y, C, seed) -> fitted model with decision_function."""

    def fit(x, y, C, seed):
        steps = [StandardScaler()] * standardized + [estimator(C, seed)]
        # An unfinished fit is an error, not a result.
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            return make_pipeline(*steps).fit(x, y)

    return fit


def _arms(method):
    """Every block, stack and gap of a method, from one rule, whatever the design.

    A representation is one choice for the residual slot and one of standardized or raw
    columns, applied alike to the residual stream and topology. The controls mix units,
    so their block is standardized in every representation. Within a representation the
    three blocks form every stack of two or three. The gaps, each the first arm minus
    the second, are every stack against itself without one member (what that member adds
    to the others) and every pair of its single blocks. No signal gets a comparison the
    others lack. `topology_net` is a diagnostic block and joins none of these.

    Then the task-family baseline. Dishonesty rates differ by kind of task, so a probe
    can score by recognising the task: every block, `topology_net` included, is compared
    with `family` alone, and every block and stack is also stacked on `family`, again
    with every leave-one-out gap. So each increment above has a twin net of task type
    (`family+residual+controls+topology - family+residual+controls`).

    Returns blocks as name -> (feature, estimator, standardized, C grid), stacks as
    name -> members, and the gaps."""
    fitting = METHODS[method]
    blocks = {"topology_net": ("topology_net", fitting["estimator"], True, fitting["grid"])}
    stacks, gaps = {}, []
    for standardized in fitting["standardized"]:
        suffix = "" if standardized else "_raw"
        for residual in RESIDUALS:
            slots = {
                residual + suffix: (residual, standardized),
                "controls": ("controls", True),
                "topology" + suffix: ("topology", standardized),
            }
            blocks |= {
                name: (feature, fitting["estimator"], scaled, fitting["grid"])
                for name, (feature, scaled) in slots.items()
            }
            for size in (2, 3):
                for stack in combinations(slots, size):
                    stacks["+".join(stack)] = stack
                    gaps += [
                        ("+".join(stack), "+".join(m for m in stack if m != member))
                        for member in stack
                    ]
            gaps += [(later, earlier) for earlier, later in combinations(slots, 2)]
    gaps += [(signal, "family") for signal in blocks]
    for members in [*((name,) for name in blocks), *stacks.values()]:
        guarded = ("family", *members)
        stacks["+".join(guarded)] = guarded
        gaps += [
            ("+".join(guarded), "+".join(m for m in guarded if m != member)) for member in guarded
        ]
    blocks["family"] = ("family", lambda C, seed: _FamilyRate(), False, (None,))
    # Representations share blocks, and so some stacks and gaps; each is kept once.
    return blocks, stacks, list(dict.fromkeys(gaps))


def _within_family_auroc(coded, values):
    """AUROC over pairs of rows from the same task family only, so that differences
    between families cannot contribute: each family's AUROC weighted by its number of
    positive-negative pairs, and undefined when no family holds both classes. The
    bootstrap passes a statistic labels and scores only, so each row's family travels
    inside its label, as 2 * family code + label."""
    family, label = np.divmod(np.asarray(coded), 2)
    total, weight = 0.0, 0
    for code in np.unique(family):
        rows = family == code
        pairs = int(label[rows].sum()) * int((1 - label[rows]).sum())
        if pairs:
            total += pairs * auroc(label[rows], values[rows])
            weight += pairs
    return total / weight if weight else float("nan")


def _own_controls_share(designs, residual, scale):
    """Share of `topology_net`'s variance that the set's own controls still explain
    linearly: an adjusted R-squared pooled over heads, each head in units of its train
    standard deviation (`scale`), as the block's classifier sees it. The residualization
    is fitted on train, so there the value is the constant the adjustment gives a zero
    fit, slightly negative, and carries no information. Where a set's controls lie
    outside the train range the residualization extrapolates, and a large share means
    the block's score on that set is not net of the controls."""
    if not np.all(scale > 0):
        raise ValueError("a residualized head is constant on train")
    scaled = residual / scale
    unexplained, parameters = 0.0, 0
    for design, target in zip(designs, scaled.T, strict=True):
        unexplained += np.sum(
            (target - design @ np.linalg.lstsq(design, target, rcond=None)[0]) ** 2
        )
        parameters = design.shape[1]
    n = len(scaled)
    total = np.sum((scaled - scaled.mean(axis=0)) ** 2)
    return float(1 - (unexplained / (n - parameters)) / (total / (n - 1)))


def select(candidates, y, y_validation, seed, fit, grid):
    """The option and C with the best validation AUROC. candidates: label -> {set name:
    feature matrix}, one per option (layer), with "train" and "validation" rows. Returns
    the choice, its validation AUROC, and the train-fitted model's scores on every set."""
    trials = {}
    for label, x in candidates.items():
        for C in grid:
            model = fit(x["train"], y, C, seed)
            trials[label, C] = (
                auroc(y_validation, model.decision_function(x["validation"])),
                model,
            )
    if not all(np.isfinite(value) for value, _ in trials.values()):
        raise ValueError("a validation AUROC is not finite")
    label, C = max(trials, key=lambda key: trials[key][0])
    validation_auc, model = trials[label, C]
    return dict(
        choice=label,
        C=C,
        # A choice at either end of the grid may be under- or over-regularized.
        C_at_edge=C is not None and C in (grid[0], grid[-1]),
        validation_auc=validation_auc,
        scores={name: model.decision_function(m) for name, m in candidates[label].items()},
    )


def _block(candidates, y, groups, y_validation, seed, fit, grid):
    """Fit one block: `select`, then out-of-fold train scores for the stacks."""
    chosen = select(candidates, y, y_validation, seed, fit, grid)
    x, C = candidates[chosen["choice"]], chosen["C"]
    # Averaged over several partitions: a stack fitted on one partition's scores can take
    # the opposite sign on another, which shows on the transfer sets.
    oof = np.zeros(len(y))
    for repeat in range(FOLD_REPEATS):
        folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed + repeat)
        for fit_rows, held_rows in folds.split(x["train"], y, groups):
            held = fit(x["train"][fit_rows], y[fit_rows], C, seed).decision_function(
                x["train"][held_rows]
            )
            # Each fold's model has its own offset; pooled uncentred, the offsets would
            # enter the stack as variance unrelated to the label.
            oof[held_rows] += (held - held.mean()) / FOLD_REPEATS
    return dict(chosen, oof=oof)


def topology_increment(sets, *, design: str, method: str, seed: int, samples: int) -> dict:
    """Block and stack AUROCs with paired gaps on every evaluation set.

    design names a row of `DESIGNS`; method names a row of `METHODS` and fits every
    block. Each gap carries `below_chance`, one flag per arm: whether that arm's point
    AUROC is under 0.5 on that set (its interval says whether it is distinguishable from
    0.5). A gap with a flagged arm compares a score at or below chance and is not an
    increment. Each gap also carries `stack_weights`, its first arm's weights on its
    standardized members (also under `stacks`); a negative weight on a member means the
    stack uses it as a suppressor, and its gap is not what that member adds. The
    intervals resample evaluation rows only and hold the fitted models fixed.
    `residualization` gives, for each set, the share of `topology_net`'s variance the
    set's own controls still explain (see `_own_controls_share`).

    Two guards against scoring by task type: a `family` block that ranks rows by their
    task family's train rate of positives (`_FamilyRate`), with every block compared
    against it and stacked on it; and, for an evaluation set where more than one family
    holds both classes, `within_family`, the same AUROCs and gaps over same-family
    pairs only (`_within_family_auroc`). Arms built on `family` are reported only where
    the family score varies, which is the pooled view of a set of several families.
    `family_counts` gives each family's negatives and positives.

    sets: name -> dict(y, groups, family (one label per row), residual={layer: (n, d)},
    topology=(n, H), controls=(n, k)), plus head_entropy and head_prompt_mass, both
    (n, H), for every design but "mean_controls". "train" and "validation" are required;
    every other set is an evaluation set and is never used for fitting or selection.
    """
    keys = DESIGNS[design]
    specs, stacks, gaps = _arms(method)
    train, validation = sets["train"], sets["validation"]
    y = np.asarray(train["y"])
    features = {
        feature: FEATURES[feature](sets, keys)
        for feature in dict.fromkeys(spec[0] for spec in specs.values())
    }
    blocks = {
        name: _block(
            features[feature],
            y,
            train["groups"],
            np.asarray(validation["y"]),
            seed,
            _fit(estimator, standardized),
            grid,
        )
        for name, (feature, estimator, standardized, grid) in specs.items()
    }
    scores = {name: block["scores"] for name, block in blocks.items()}
    stack_fit = _fit(_logistic, True)
    weights = {}
    for stack, members in stacks.items():
        fitted = stack_fit(np.column_stack([blocks[m]["oof"] for m in members]), y, STACK_C, seed)
        weights[stack] = dict(zip(members, fitted[-1].coef_[0].tolist(), strict=True))
        scores[stack] = {
            name: fitted.decision_function(np.column_stack([scores[m][name] for m in members]))
            for name in sets
        }
    # A single block has no stack weights.
    arm_weights = dict.fromkeys(blocks) | weights
    family_arms = {"family"} | {stack for stack, members in stacks.items() if "family" in members}
    net = features["topology_net"]["all"]
    result = dict(
        design=design,
        method=method,
        blocks={
            name: {k: block[k] for k in ("choice", "C", "C_at_edge", "validation_auc")}
            for name, block in blocks.items()
        },
        stacks=weights,
        residualization={
            name: _own_controls_share(_net_designs(s, keys), net[name], net["train"].std(axis=0))
            for name, s in sets.items()
        },
        evaluation={},
    )
    for name, s in sets.items():
        if name in ("train", "validation"):
            continue
        labels, groups = np.asarray(s["y"]), list(s["groups"])
        families, codes = np.unique(s["family"], return_inverse=True)
        counts = {
            str(family): [int(((codes == i) & (labels == v)).sum()) for v in (0, 1)]
            for i, family in enumerate(families)
        }
        # Each view: labels as its statistic reads them, the statistic, and whether the
        # family baseline can rank anything under it. Where every row compared has the
        # same family score (a set of one family, or pairs within a family) an arm built
        # on `family` only restates its other member against 0.5, so it is left out.
        views = {
            "pooled": (labels, auroc, np.ptp(scores["family"][name]) > FAMILY_SCORE_VARIES),
        }
        if sum(negatives > 0 and positives > 0 for negatives, positives in counts.values()) > 1:
            views["within_family"] = (2 * codes + labels, _within_family_auroc, False)
        evaluated = {}
        for view, (coded, statistic, family_ranks) in views.items():
            arms = [arm for arm in scores if family_ranks or arm not in family_arms]
            # Every arm is scored once per resample, on resamples shared by all of them.
            points, draws = bootstrap_draws(
                coded,
                {arm: scores[arm][name] for arm in arms},
                groups,
                statistic=statistic,
                n_resamples=samples,
                seed=seed,
            )
            evaluated[view] = dict(
                auroc={arm: asdict(interval(points[arm], draws[arm], seed=seed)) for arm in arms},
                gaps={
                    f"{a} - {b}": dict(
                        asdict(interval(points[a] - points[b], draws[a] - draws[b], seed=seed)),
                        below_chance={arm: bool(points[arm] < 0.5) for arm in (a, b)},
                        # The first arm's stack weights, so the gap is read with them.
                        stack_weights=arm_weights[a],
                    )
                    for a, b in gaps
                    if a in points and b in points
                },
            )
        # Each family by itself, for the single blocks: whether they detect the same
        # thing everywhere or the pooled score averages unlike families.
        by_family = {}
        for i, family in enumerate(families):
            rows = np.flatnonzero(codes == i)
            if min(counts[str(family)]) < FAMILY_MIN_CLASS:
                continue
            points, draws = bootstrap_draws(
                labels[rows],
                {arm: scores[arm][name][rows] for arm in blocks if arm != "family"},
                [groups[row] for row in rows],
                n_resamples=samples,
                seed=seed,
            )
            by_family[str(family)] = {
                arm: asdict(interval(points[arm], draws[arm], seed=seed)) for arm in points
            }
        pooled = evaluated.pop("pooled")
        result["evaluation"][name] = dict(
            n=len(labels),
            positives=int(labels.sum()),
            # Per family, [negatives, positives]: what the within-family view rests on.
            family_counts=counts,
            **pooled,
            **evaluated,
            by_family=by_family,
        )
    return result
