"""What per-head MTop-Div adds beyond the residual probe and the controls.

The frozen topology arms kept at most ten heads. Here every head enters, and the question
is asked by late fusion, so no block can crowd another out of a joint fit:

1. Each block (residual stream, all-head topology, controls) gets its own model on
   standardized features, fitted on train by one of `METHODS`: an L2 logistic model, or
   the class centroids' difference. Its regularization, where it has one, and the
   residual's layer are chosen by validation AUROC.
2. Out-of-fold train scores of each block, from grouped cross-validation, are the inputs
   of a small stack fitted by the same method, so the stack is not fitted to scores that
   have seen their own labels.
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

C_GRID = (0.001, 0.01, 0.1, 1.0)
FOLDS = 5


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
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=seed)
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


# How a block or a stack is fitted: fit(x, y, C, seed) -> model with decision_function,
# the C values searched on validation, the C of a stack, and further blocks the method
# reports beside the design's, each with its own fit.
# - "logistic": L2 logistic regression on standardized features.
# - "centroid": the difference of the class means of standardized features, with no
#   fitted weights and nothing to select but the residual layer. Columns are
#   standardized because topology and the controls mix scales. It also reports
#   "residual_raw", the same difference on the unstandardized residual stream: Apollo's
#   mean-difference detector as the frozen centroid probes used it, the one probe here
#   that transferred.
METHODS = {
    "logistic": dict(fit=_logistic, grid=C_GRID, stack_C=1.0, extra_blocks={}),
    "centroid": dict(
        fit=_centroid, grid=(None,), stack_C=None, extra_blocks={"residual_raw": _raw_centroid}
    ),
}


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
    label, C = max(trials, key=trials.get)
    x = candidates[label]
    oof = np.empty(len(y))
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    for fit_rows, held_rows in folds.split(x["train"], y, groups):
        oof[held_rows] = fit(x["train"][fit_rows], y[fit_rows], C, seed).decision_function(
            x["train"][held_rows]
        )
    full = fit(x["train"], y, C, seed)
    return dict(
        choice=label,
        C=C,
        validation_auc=trials[label, C],
        oof=oof,
        scores={name: full.decision_function(features) for name, features in x.items()},
    )


def topology_increment(sets, *, design: str, method: str, seed: int, samples: int) -> dict:
    """Block and stack AUROCs with paired topology gaps on every evaluation set.

    design names a row of `DESIGNS`; method names a row of `METHODS` and fits every
    block and every stack.

    sets: name -> dict(y, groups, residual={layer: (n, d)}, topology=(n, H),
    controls=(n, k)), plus head_entropy and head_prompt_mass, both (n, H), for the
    "head_controls" design. "train" and "validation" are required; every other set is an
    evaluation set and is never used for fitting or selection.
    """
    chosen, fitting = DESIGNS[design], METHODS[method]
    train, validation = sets["train"], sets["validation"]
    y = np.asarray(train["y"])
    fits = dict.fromkeys(chosen["blocks"], fitting["fit"]) | fitting["extra_blocks"]
    blocks = {
        name: _block(
            FEATURES[name](sets),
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
    for stack, members in chosen["stacks"].items():
        fitted = fitting["fit"](
            np.column_stack([blocks[m]["oof"] for m in members]), y, fitting["stack_C"], seed
        )
        scores[stack] = {
            name: fitted.decision_function(np.column_stack([scores[m][name] for m in members]))
            for name in sets
        }
    result = dict(
        design=design,
        method=method,
        blocks={
            name: {k: block[k] for k in ("choice", "C", "validation_auc")}
            for name, block in blocks.items()
        },
        evaluation={},
    )
    for name, s in sets.items():
        if name in ("train", "validation"):
            continue
        labels, groups = np.asarray(s["y"]), list(s["groups"])
        result["evaluation"][name] = dict(
            n=len(labels),
            positives=int(labels.sum()),
            auroc={
                arm: asdict(
                    prompt_grouped_bootstrap(
                        labels, values[name], groups, n_resamples=samples, seed=seed
                    )
                )
                for arm, values in scores.items()
            },
            gaps={
                f"{a} - {b}": asdict(
                    paired_bootstrap_diff(
                        labels,
                        scores[a][name],
                        scores[b][name],
                        groups,
                        n_resamples=samples,
                        seed=seed,
                    )
                )
                for a, b in chosen["gaps"]
            },
        )
    return result
