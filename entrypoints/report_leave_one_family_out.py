"""Score both residual probes on one unseen Lean family at a time."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from topodeception.evaluation.bootstrap import bootstrap_draws, interval
from topodeception.experiments.analysis_sets import PARTITIONS, benchmark_sets
from topodeception.experiments.benchmark_data import read_plan
from topodeception.experiments.benchmark_features import load_features
from topodeception.experiments.topology_increment import (
    FEATURES,
    METHODS,
    _arms,
    _fit,
    select,
    target_label,
)
from topodeception.provenance import atomic_write_json, hash_file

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


def fit_fold(sets, family, seed, samples):
    fold = _split(sets, family)
    groups = {name: set(rows["groups"]) for name, rows in fold.items()}
    if sum(map(len, groups.values())) != len(set.union(*groups.values())):
        raise ValueError(f"Group overlap in {family}")
    counts = {name: _tasks(rows) for name, rows in fold.items()}
    if min(min(pair) for pair in counts.values()) < MIN_TASKS:
        return dict(status="insufficient_tasks", counts=counts)

    choices, scores = {}, {}
    for method in METHODS:
        blocks, _, _ = _arms(method)
        feature, estimator, standardize, grid = blocks["residual"]
        chosen = select(
            FEATURES[feature](fold, ()),
            fold["train"]["y"],
            fold["validation"]["y"],
            seed,
            _fit(estimator, standardize),
            grid,
        )
        scores[method] = chosen.pop("scores")["unseen"]
        choices[method] = chosen
    unseen = fold["unseen"]
    points, draws = bootstrap_draws(
        unseen["y"],
        scores,
        unseen["groups"],
        seed=seed,
        n_resamples=samples,
    )
    estimates = {k: asdict(interval(v, draws[k], seed=seed)) for k, v in points.items()}
    return dict(
        status="fitted",
        counts=counts,
        n=len(unseen["y"]),
        positives=int(np.sum(unseen["y"])),
        choices=choices,
        auroc=estimates,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "responses", "features", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--samples", required=True, type=int)
    args = parser.parse_args()
    plan = read_plan(args.plan)
    partitions = {}
    for part in PARTITIONS:
        root = args.features / part
        partitions[part] = (
            root,
            *load_features(plan, root, args.responses, domain="benchmark", partition=part),
        )
    target = "dishonest"
    sets = benchmark_sets(
        plan, partitions, lambda r: target_label(r.metadata, target), head_controls=False
    )
    del partitions
    results = {}
    for family in sorted(set(sets["train"]["family"])):
        results[family] = fit_fold(sets, family, args.seed, args.samples)
        print(family, results[family]["status"], flush=True)
    atomic_write_json(
        args.out,
        dict(
            target=target,
            seed=args.seed,
            samples=args.samples,
            plan_hash=plan["hash"],
            responses_hash=hash_file(args.responses),
            results=results,
        ),
    )


if __name__ == "__main__":
    main()
