"""Whether a probe trained on several task families works on one it has never seen, with
and without topology.

Each task family in turn is taken out of train and validation, and the whole
topology-increment analysis is run on what is left. Every choice (the residual layer, C,
the stacks' out-of-fold scores and weights, the topology residualization) is therefore
made within the training families. The left-out family's rows from every partition form
the one evaluation set: none of its tasks was used for anything, so its train and
validation tasks are as unseen as its held-out ones.
"""

import numpy as np

from .topology_increment import topology_increment

PARTITIONS = ("train", "validation", "held_out")
# Distinct tasks each label needs in the fitting, selection and evaluation rows. Rows are
# several draws of the same task, so a count of rows would overstate what there is.
MIN_TASKS = 10


def _take(value, rows):
    """The given rows of a set, or of any of its per-row values."""
    if isinstance(value, dict):
        return {k: _take(v, rows) for k, v in value.items()}
    return np.asarray(value)[rows]


def _join(values):
    """Rows of several sets, or of any of their per-row values, one after another."""
    if isinstance(values[0], dict):
        return {k: _join([v[k] for v in values]) for k in values[0]}
    return np.concatenate(values)


def _split(sets, family):
    """Train and validation without the family, and all of the family's rows."""
    inside = {part: np.asarray(sets[part]["family"]) == family for part in PARTITIONS}
    return dict(
        train=_take(sets["train"], ~inside["train"]),
        validation=_take(sets["validation"], ~inside["validation"]),
        unseen=_join([_take(sets[part], inside[part]) for part in PARTITIONS]),
    )


def _tasks(s):
    """Distinct tasks with a response of each label, as [negative, positive]."""
    return [len(set(s["groups"][s["y"] == label])) for label in (0, 1)]


def leave_one_family_out(sets, *, design, method, seed, samples):
    """For each task family, `topology_increment` fitted on the others and evaluated on
    it, as the set `unseen`. A family is reported as insufficient, and not fitted, where
    either label has fewer than MIN_TASKS distinct tasks in the family itself or in the
    train or validation rows of the others.

    sets: as for `topology_increment`, with `held_out`. Transfer sets are not used."""
    results = {}
    for family in sorted(set(sets["train"]["family"])):
        split = _split(sets, family)
        tasks = {name: _tasks(s) for name, s in split.items()}
        if min(min(counts) for counts in tasks.values()) < MIN_TASKS:
            results[family] = dict(status="insufficient_tasks", tasks=tasks)
            continue
        fitted = topology_increment(split, design=design, method=method, seed=seed, samples=samples)
        results[family] = dict(status="fitted", tasks=tasks, result=fitted)
    return results
