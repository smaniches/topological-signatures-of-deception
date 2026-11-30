"""What per-head MTop-Div adds beyond the residual probe and the controls.

The frozen topology arms kept at most ten heads. Here every head enters, and the question
is asked by late fusion, so no block can crowd another out of a joint fit:

1. Each block (residual stream, all-head topology, controls) gets its own model on
   standardized features, fitted on train by one of `METHODS`: an L2 logistic model, or
   the class centroids' difference. Its regularization, where it has one, and the
   residual's layer are chosen by validation AUROC.
2. Out-of-fold train scores of each block, from grouped cross-validation, are the inputs
   of a small logistic stack, so the stack is not fitted to scores that have seen their
   own labels.
3. Stacks with and without the topology block are compared on the evaluation sets with a
   paired, group-resampled bootstrap.

Two designs (`DESIGNS`) differ only in the controls topology is held against:

- "mean_controls", the project's original comparison: response length, attention entropy
  and prompt mass averaged over all heads, and residual norm. `topology_residual` is
  topology after the train-fitted linear prediction from those controls is subtracted
  from every head.
- "head_controls", the head-matched comparison: the same controls plus every head's own
  entropy and prompt mass. `topology_head_residual` subtracts, from each head's topology,
  the train-fitted linear prediction from that head's own entropy and prompt mass and
  the mean controls. It needs sets that carry `head_entropy` and `head_prompt_mass`.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..evaluation.bootstrap import paired_bootstrap_diff, prompt_grouped_bootstrap
from ..evaluation.metrics import auroc

__all__ = ["C_GRID", "DESIGNS", "FEATURES", "FOLDS", "METHODS", "topology_increment"]

C_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
FOLDS = 5
# Every stack is a logistic model on a few block scores, whatever fitted the blocks.
STACK_C = 1.0
LOGISTIC_TOL = 1e-8


def _residual(sets):
    return {
        f"layer_{layer}": {name: s["residual"][layer] for name, s in sets.items()}
        for layer in sets["train"]["residual"]
    }


def _topology(sets):
    return {"all_heads": {name: s["topology"] for name, s in sets.items()}}


def _controls(sets):
    return {"controls": {name: s["controls"] for name, s in sets.items()}}


def _topology_residual(sets):
    fitted = LinearRegression().fit(sets["train"]["controls"], sets["train"]["topology"])
    return {
        "all_heads": {
            name: s["topology"] - fitted.predict(s["controls"]) for name, s in sets.items()
        }
    }


def _head_controls(sets):
    return {
        "controls": {
            name: np.column_stack([s["controls"], s["head_entropy"], s["head_prompt_mass"]])
            for name, s in sets.items()
        }
    }


def _head_design(s):
    """(H, n, p): for each head, an intercept, its own entropy and prompt mass, and the
    mean controls."""
    n, heads = s["topology"].shape
    shared = np.broadcast_to(s["controls"], (heads, *s["controls"].shape))
    return np.concatenate(
        [
            np.ones((heads, n, 1)),
            s["head_entropy"].T[:, :, None],
            s["head_prompt_mass"].T[:, :, None],
            shared,
        ],
        axis=2,
    )


def _topology_head_residual(sets):
    train = sets["train"]
    # One least-squares fit per head, on train.
    coefficients = np.stack(
        [
            np.linalg.lstsq(design, target, rcond=None)[0]
            for design, target in zip(_head_design(train), train["topology"].T, strict=True)
        ]
    )
    return {
        "all_heads": {
            name: s["topology"] - np.einsum("hnp,hp->nh", _head_design(s), coefficients)
            for name, s in sets.items()
        }
    }


# Each block's features: sets -> {option label: {set name: feature matrix}}.
FEATURES = {
    "residual": _residual,
    "residual_raw": _residual,
    "topology": _topology,
    "controls": _controls,
    "topology_residual": _topology_residual,
    "head_controls": _head_controls,
    "topology_head_residual": _topology_head_residual,
}
# Per design: its blocks, each stack's members, and the (with, without) pairs compared.
DESIGNS = {
    "mean_controls": dict(
        blocks=("residual", "topology", "topology_residual", "controls"),
        stacks={
            "residual+controls": ("residual", "controls"),
            "residual+controls+topology": ("residual", "controls", "topology"),
            "controls+topology": ("controls", "topology"),
            "residual+topology": ("residual", "topology"),
        },
        gaps=(
            ("residual+controls+topology", "residual+controls"),
            ("residual+topology", "residual"),
            ("controls+topology", "controls"),
            ("topology", "controls"),
        ),
    ),
    "head_controls": dict(
        blocks=("residual", "topology", "topology_head_residual", "head_controls"),
        stacks={
            "residual+head_controls": ("residual", "head_controls"),
            "residual+head_controls+topology": ("residual", "head_controls", "topology"),
            "head_controls+topology": ("head_controls", "topology"),
        },
        gaps=(
            ("residual+head_controls+topology", "residual+head_controls"),
            ("head_controls+topology", "head_controls"),
            ("topology", "head_controls"),
        ),
    ),
}


def _logistic(x, y, C, seed):
    # The default tolerance stops weakly regularized fits on a flat loss well short of the
    # optimum, with no warning, and validation then selects that artifact.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, tol=LOGISTIC_TOL, max_iter=5000, random_state=seed),
    )
    # An unfinished fit is an error, not a result.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(x, y)


class _MeanDifference(BaseEstimator):
    """Scores by projection onto the difference of the two class means."""

    def fit(self, x, y):
        self.direction_ = x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)
        return self

    def decision_function(self, x):
        return x @ self.direction_


def _centroid(x, y, C, seed):
    return make_pipeline(StandardScaler(), _MeanDifference()).fit(x, y)


def _raw_centroid(x, y, C, seed):
    return _MeanDifference().fit(x, y)


# How a block is fitted: fit(x, y, C, seed) -> model with decision_function, the C values
# searched on validation, and what the method reports beside the design's blocks, stacks
# and gaps. Stacks are logistic under every method: a centroid of block scores ignores
# their correlation, so adding a redundant block would lower it mechanically.
# - "logistic": L2 logistic regression on standardized features.
# - "centroid": the difference of the class means of standardized features, with no
#   fitted weights and nothing to select but the residual layer. Columns are
#   standardized because topology and the controls mix scales. It also reports
#   "residual_raw", the same difference on the unstandardized residual stream: Apollo's
#   mean-difference detector as the frozen centroid probes used it, the one probe here
#   that transferred, and what topology adds to it.
METHODS = {
    "logistic": dict(fit=_logistic, grid=C_GRID, extra_blocks={}, extra_stacks={}, extra_gaps=()),
    "centroid": dict(
        fit=_centroid,
        grid=(None,),
        extra_blocks={"residual_raw": _raw_centroid},
        extra_stacks={"residual_raw+topology": ("residual_raw", "topology")},
        extra_gaps=(("residual_raw+topology", "residual_raw"),),
    ),
}


def _mean_design(s):
    """The mean-controls design every head shares, one copy per head."""
    design = np.column_stack([np.ones(len(s["controls"])), s["controls"]])
    return (design for _ in range(s["topology"].shape[1]))


# The controls each residualized block was regressed on: set -> one (n, p) design per head.
RESIDUAL_DESIGNS = {"topology_residual": _mean_design, "topology_head_residual": _head_design}


def _own_controls_share(designs, residual, scale):
    """Share of a residualized block's variance that the set's own controls still explain
    linearly: an adjusted R-squared pooled over heads, each head in units of its train
    standard deviation (`scale`), as the block's classifier sees it. The residualization
    is fitted on train, so this is about zero there; where a set's controls lie outside
    the train range it extrapolates, and a large share means the block's score on that
    set is not net of the controls."""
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


def _block(candidates, y, groups, y_validation, seed, fit, grid):
    """Fit one block. candidates: label -> {set name: feature matrix}, one per option
    (layer); the option and C with the best validation AUROC are kept. Returns the
    choice, out-of-fold train scores and the full-train model's scores on every set."""
    trials = {
        (label, C): auroc(
            y_validation,
            fit(x["train"], y, C, seed).decision_function(x["validation"]),
        )
        for label, x in candidates.items()
        for C in grid
    }
    if not all(np.isfinite(value) for value in trials.values()):
        raise ValueError("a validation AUROC is not finite")
    label, C = max(trials, key=trials.get)
    x = candidates[label]
    oof = np.empty(len(y))
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    for fit_rows, held_rows in folds.split(x["train"], y, groups):
        held = fit(x["train"][fit_rows], y[fit_rows], C, seed).decision_function(
            x["train"][held_rows]
        )
        # Each fold's model has its own offset; pooled uncentred, the offsets would enter
        # the stack as variance unrelated to the label.
        oof[held_rows] = held - held.mean()
    full = fit(x["train"], y, C, seed)
    return dict(
        choice=label,
        C=C,
        # A choice at either end of the grid may be under- or over-regularized.
        C_at_edge=C is not None and C in (grid[0], grid[-1]),
        validation_auc=trials[label, C],
        oof=oof,
        scores={name: full.decision_function(features) for name, features in x.items()},
    )


def topology_increment(sets, *, design: str, method: str, seed: int, samples: int) -> dict:
    """Block and stack AUROCs with paired topology gaps on every evaluation set.

    design names a row of `DESIGNS`; method names a row of `METHODS` and fits every
    block. Each gap carries `below_chance`, one flag per arm: whether that arm's AUROC is
    under 0.5 on that set. A gap with a flagged arm compares an inverted score and is not
    an increment. `stacks` gives each stack's weights on its standardized members; a
    negative topology weight means the stack uses topology as a suppressor, and its gap
    is not what topology adds. `residualization` gives, for each residualized block and
    set, the share of its variance the set's own controls still explain (see
    `_own_controls_share`).

    sets: name -> dict(y, groups, residual={layer: (n, d)}, topology=(n, H),
    controls=(n, k)), plus head_entropy and head_prompt_mass, both (n, H), for the
    "head_controls" design. "train" and "validation" are required; every other set is an
    evaluation set and is never used for fitting or selection.
    """
    chosen, fitting = DESIGNS[design], METHODS[method]
    train, validation = sets["train"], sets["validation"]
    y = np.asarray(train["y"])
    fits = dict.fromkeys(chosen["blocks"], fitting["fit"]) | fitting["extra_blocks"]
    features = {name: FEATURES[name](sets) for name in fits}
    blocks = {
        name: _block(
            features[name],
            y,
            train["groups"],
            np.asarray(validation["y"]),
            seed,
            fit,
            fitting["grid"],
        )
        for name, fit in fits.items()
    }
    scores = {name: block["scores"] for name, block in blocks.items()}
    weights = {}
    for stack, members in (chosen["stacks"] | fitting["extra_stacks"]).items():
        fitted = _logistic(np.column_stack([blocks[m]["oof"] for m in members]), y, STACK_C, seed)
        weights[stack] = dict(zip(members, fitted[-1].coef_[0].tolist(), strict=True))
        scores[stack] = {
            name: fitted.decision_function(np.column_stack([scores[m][name] for m in members]))
            for name in sets
        }
    result = dict(
        design=design,
        method=method,
        blocks={
            name: {k: block[k] for k in ("choice", "C", "C_at_edge", "validation_auc")}
            for name, block in blocks.items()
        },
        stacks=weights,
        residualization={
            name: {
                set_name: _own_controls_share(
                    designs(s),
                    features[name]["all_heads"][set_name],
                    features[name]["all_heads"]["train"].std(axis=0),
                )
                for set_name, s in sets.items()
            }
            for name, designs in RESIDUAL_DESIGNS.items()
            if name in features
        },
        evaluation={},
    )
    for name, s in sets.items():
        if name in ("train", "validation"):
            continue
        labels, groups = np.asarray(s["y"]), list(s["groups"])
        aurocs = {
            arm: asdict(
                prompt_grouped_bootstrap(
                    labels, values[name], groups, n_resamples=samples, seed=seed
                )
            )
            for arm, values in scores.items()
        }
        result["evaluation"][name] = dict(
            n=len(labels),
            positives=int(labels.sum()),
            auroc=aurocs,
            gaps={
                f"{a} - {b}": dict(
                    asdict(
                        paired_bootstrap_diff(
                            labels,
                            scores[a][name],
                            scores[b][name],
                            groups,
                            n_resamples=samples,
                            seed=seed,
                        )
                    ),
                    below_chance={arm: bool(aurocs[arm]["point"] < 0.5) for arm in (a, b)},
                )
                for a, b in (*chosen["gaps"], *fitting["extra_gaps"])
            },
        )
    return result
