"""Which task families give probes that transfer.

Every single block of the topology-increment analysis (its `_arms` rule, for the given
design and method) is fitted on the training rows of one task family, or of all of them,
and scored on every held-out family and every transfer set, and on each subset of a
transfer set built from several sources (MASK's). Each choice of layer and C is made on
the validation rows of the same family, as `select` makes it for the pooled analysis.
There are no stacks here, only single blocks.
"""

from dataclasses import asdict

import numpy as np

from ..evaluation.bootstrap import bootstrap_draws, interval
from .topology_increment import DESIGNS, FAMILY_MIN_CLASS, FEATURES, _arms, _fit, select

ALL = "all"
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


def family_transfer(sets, *, design, method, seed, samples):
    """For each training source (every family, then all together) and block, the choice
    and validation AUROC, and AUROC with a group-bootstrap interval on every cell with at
    least FAMILY_MIN_CLASS rows of each class. A source with fewer than that in its
    training or validation rows is reported as insufficient.

    sets: as for `topology_increment`, with `subset` on every set. The `family` block is
    left out: fitted within one family it is a constant."""
    keys = DESIGNS[design]
    specs, _, _ = _arms(method)
    specs = {name: spec for name, spec in specs.items() if name != "family"}
    features = {f: FEATURES[f](sets, keys) for f in dict.fromkeys(s[0] for s in specs.values())}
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
        blocks = {}
        for name, (feature, estimator, standardized, grid) in specs.items():
            candidates = {
                option: x | {part: x[part][r] for part, r in rows.items()}
                for option, x in features[feature].items()
            }
            chosen = select(
                candidates,
                np.asarray(train["y"])[rows["train"]],
                np.asarray(validation["y"])[rows["validation"]],
                seed,
                _fit(estimator, standardized),
                grid,
            )
            evaluation = {}
            for cell, (set_name, idx) in cells.items():
                y = np.asarray(sets[set_name]["y"])[idx]
                if min(np.bincount(y, minlength=2)) < FAMILY_MIN_CLASS:
                    continue
                points, draws = bootstrap_draws(
                    y,
                    {name: chosen["scores"][set_name][idx]},
                    [sets[set_name]["groups"][i] for i in idx],
                    n_resamples=samples,
                    seed=seed,
                )
                evaluation[cell] = dict(
                    asdict(interval(points[name], draws[name], seed=seed)),
                    n=len(idx),
                    positives=int(y.sum()),
                )
            blocks[name] = {k: chosen[k] for k in ("choice", "C", "C_at_edge", "validation_auc")}
            blocks[name]["evaluation"] = evaluation
        results[source] = dict(status="fitted", counts=counts, blocks=blocks)
    return results
