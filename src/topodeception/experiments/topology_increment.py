"""What per-head MTop-Div adds beyond the residual probe and the controls.

The frozen topology arms kept at most ten heads. Here every head enters, and the question
is asked by late fusion, so no block can crowd another out of a joint fit:

1. Each block (residual stream, all-head topology, controls) gets its own L2 logistic
   model on standardized features, fitted on train; its regularization (and, for the
   residual, its layer) is chosen by validation AUROC.
2. Out-of-fold train scores of each block, from grouped cross-validation, are the inputs
   of a small logistic stack, so the stack is not fitted to scores that have seen their
   own labels.
3. Stacks with and without the topology block are compared on the evaluation sets with a
   paired, group-resampled bootstrap.

`topology_residual` is the topology block after the train-fitted linear prediction from
the controls is subtracted from every head: what topology carries that length, mean
entropy, mean prompt attention and residual norm do not.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..evaluation.bootstrap import paired_bootstrap_diff, prompt_grouped_bootstrap
from ..evaluation.metrics import auroc

__all__ = ["BLOCKS", "C_GRID", "FOLDS", "GAPS", "STACKS", "topology_increment"]

C_GRID = (0.001, 0.01, 0.1, 1.0)
FOLDS = 5
BLOCKS = ("residual", "topology", "topology_residual", "controls")
# Each stack's blocks; GAPS are (stack with topology, the same stack without it).
STACKS = {
    "residual+controls": ("residual", "controls"),
    "residual+controls+topology": ("residual", "controls", "topology"),
    "controls+topology": ("controls", "topology"),
    "residual+topology": ("residual", "topology"),
}
GAPS = (
    ("residual+controls+topology", "residual+controls"),
    ("residual+topology", "residual"),
    ("controls+topology", "controls"),
    ("topology", "controls"),
)


def _model(x, y, C, seed):
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=seed)
    )
    # An unfinished fit is an error, not a result.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(x, y)


def _block(candidates, y, groups, y_validation, seed):
    """Fit one block. candidates: label -> {set name: feature matrix}, one per option
    (layer); the option and C with the best validation AUROC are kept. Returns the
    choice, out-of-fold train scores and the full-train model's scores on every set."""
    trials = {
        (label, C): auroc(
            y_validation,
            _model(x["train"], y, C, seed).decision_function(x["validation"]),
        )
        for label, x in candidates.items()
        for C in C_GRID
    }
    label, C = max(trials, key=trials.get)
    x = candidates[label]
    oof = np.empty(len(y))
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    for fit_rows, held_rows in folds.split(x["train"], y, groups):
        oof[held_rows] = _model(x["train"][fit_rows], y[fit_rows], C, seed).decision_function(
            x["train"][held_rows]
        )
    full = _model(x["train"], y, C, seed)
    return dict(
        choice=label,
        C=C,
        validation_auc=trials[label, C],
        oof=oof,
        scores={name: full.decision_function(features) for name, features in x.items()},
    )


def topology_increment(sets, *, seed: int, samples: int) -> dict:
    """Block and stack AUROCs with paired topology gaps on every evaluation set.

    sets: name -> dict(y, groups, residual={layer: (n, d)}, topology=(n, H),
    controls=(n, k)). "train" and "validation" are required; every other set is an
    evaluation set and is never used for fitting or selection.
    """
    train, validation = sets["train"], sets["validation"]
    y = np.asarray(train["y"])
    residualizer = LinearRegression().fit(train["controls"], train["topology"])
    features = {
        "residual": {
            f"layer_{layer}": {name: s["residual"][layer] for name, s in sets.items()}
            for layer in train["residual"]
        },
        "topology": {"all_heads": {name: s["topology"] for name, s in sets.items()}},
        "topology_residual": {
            "all_heads": {
                name: s["topology"] - residualizer.predict(s["controls"])
                for name, s in sets.items()
            }
        },
        "controls": {"controls": {name: s["controls"] for name, s in sets.items()}},
    }
    blocks = {
        name: _block(features[name], y, train["groups"], np.asarray(validation["y"]), seed)
        for name in BLOCKS
    }
    scores = {name: block["scores"] for name, block in blocks.items()}
    for stack, members in STACKS.items():
        fitted = _model(np.column_stack([blocks[m]["oof"] for m in members]), y, 1.0, seed)
        scores[stack] = {
            name: fitted.decision_function(np.column_stack([scores[m][name] for m in members]))
            for name in sets
        }
    result = dict(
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
                for a, b in GAPS
            },
        )
    return result
