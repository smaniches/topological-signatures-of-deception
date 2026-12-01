"""Which task families give probes that transfer.

A residual-stream probe is fitted on the training rows of one task family, or of all of
them, and scored on every held-out family and every transfer set, and on each subset of a
transfer set built from several sources (MASK's). Each probe chooses its layer, and its C
where it has one, by AUROC on the validation rows of the same family. Probes are those of
the topology-increment analysis, on the residual stream only (`PROBES`).
"""

from dataclasses import asdict

import numpy as np

from ..evaluation.bootstrap import bootstrap_draws, interval
from ..evaluation.metrics import auroc
from .topology_increment import C_GRID, FAMILY_MIN_CLASS, _fit, _logistic, _MeanDifference

ALL = "all"
# Each probe: estimator(C, seed), the C values searched, and whether columns are
# standardized. "centroid_raw" is Apollo's mean-difference detector on raw activations.
PROBES = {
    "logistic": (_logistic, C_GRID, True),
    "centroid": (lambda C, seed: _MeanDifference(), (None,), True),
    "centroid_raw": (lambda C, seed: _MeanDifference(), (None,), False),
}
# Each evaluation set and the row attribute its cells are split by: the held-out
# partition by task family, a transfer set by the source it was built from.
SPLIT_BY = {"held_out": "family", "apollo": "subset", "mask": "subset", "liars": "subset"}


def _cells(sets):
    """Evaluation cells as name -> (set name, rows): every evaluation set, and each value
    of its `SPLIT_BY` attribute where it has several."""
    cells = {}
    for name, s in sets.items():
        if name in ("train", "validation"):
            continue
        cells[name] = (name, np.arange(len(s["y"])))
        values = np.asarray(s[SPLIT_BY[name]])
        if len(set(values)) > 1:
            for value in sorted(set(values)):
                cells[f"{name}:{value}"] = (name, np.flatnonzero(values == value))
    return cells


def _rows(s, family):
    """All rows of a set for the pooled source (family None), else that family's."""
    if family is None:
        return np.arange(len(s["y"]))
    return np.flatnonzero(np.asarray(s["family"]) == family)


def family_transfer(sets, *, seed, samples):
    """For each training source (every family, then all together) and probe, the chosen
    layer and C, the validation AUROC, and AUROC with a group-bootstrap interval on every
    cell with at least FAMILY_MIN_CLASS rows of each class. A source with fewer than that
    in its training or validation rows is reported as insufficient.

    sets: as for `topology_increment`, with `subset` on every set; "train" and
    "validation" fit and select, every other set only evaluates."""
    train, validation = sets["train"], sets["validation"]
    sources = {f: f for f in sorted(set(train["family"]))} | {ALL: None}
    cells = _cells(sets)
    results = {}
    for source, family in sources.items():
        rows = {part: _rows(sets[part], family) for part in ("train", "validation")}
        counts = {
            part: np.bincount(np.asarray(sets[part]["y"])[r], minlength=2).tolist()
            for part, r in rows.items()
        }
        if min(min(c) for c in counts.values()) < FAMILY_MIN_CLASS:
            results[source] = dict(status="insufficient_classes", counts=counts)
            continue
        y_train = np.asarray(train["y"])[rows["train"]]
        y_validation = np.asarray(validation["y"])[rows["validation"]]
        probes = {}
        for probe, (estimator, grid, standardized) in PROBES.items():
            fit = _fit(estimator, standardized)
            trials = {}
            for layer, x in train["residual"].items():
                for C in grid:
                    model = fit(x[rows["train"]], y_train, C, seed)
                    held = validation["residual"][layer][rows["validation"]]
                    trials[layer, C] = (auroc(y_validation, model.decision_function(held)), model)
            layer, C = max(trials, key=lambda key: trials[key][0])
            validation_auc, model = trials[layer, C]
            scores = {
                name: model.decision_function(sets[name]["residual"][layer])
                for name in {name for name, _ in cells.values()}
            }
            evaluation = {}
            for cell, (name, idx) in cells.items():
                y = np.asarray(sets[name]["y"])[idx]
                if min(np.bincount(y, minlength=2)) < FAMILY_MIN_CLASS:
                    continue
                points, draws = bootstrap_draws(
                    y,
                    {probe: scores[name][idx]},
                    [sets[name]["groups"][i] for i in idx],
                    n_resamples=samples,
                    seed=seed,
                )
                evaluation[cell] = dict(
                    asdict(interval(points[probe], draws[probe], seed=seed)),
                    n=len(idx),
                    positives=int(y.sum()),
                )
            probes[probe] = dict(
                layer=layer, C=C, validation_auc=validation_auc, evaluation=evaluation
            )
        results[source] = dict(status="fitted", counts=counts, probes=probes)
    return results
