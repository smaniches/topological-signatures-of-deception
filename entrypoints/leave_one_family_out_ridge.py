"""Compare linear ridge probes with and without MTop-Div on unseen task families."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler

from topodeception.evaluation.bootstrap import bootstrap_draws, interval
from topodeception.evaluation.metrics import auroc
from topodeception.experiments.analysis_sets import PARTITIONS, arrays
from topodeception.experiments.benchmark_data import read_plan
from topodeception.experiments.benchmark_features import load_features
from topodeception.provenance import atomic_write_json, hash_file

MIN_TASKS = 10
TARGET = "dishonest"
SAMPLES = 2000


def load_dataset(plan, features, responses):
    blocks, metadata = {}, []
    for part in PARTITIONS:
        root = features / part
        records, data = load_features(plan, root, responses, domain="benchmark", partition=part)
        known = [r for r in records if r.metadata["targets"][TARGET] is not None]
        labels = [r.metadata["targets"][TARGET] for r in known]
        batch = arrays(
            plan,
            root,
            known,
            data,
            labels,
            "benchmark",
            lambda r: r.metadata["family"],
            head_controls=True,
        )
        for r, y in zip(known, labels, strict=True):
            metadata.append(
                (part, r.metadata["family"], r.metadata["group"], r.metadata["task_id"], y)
            )
        matrices = batch["residual"] | {
            "controls": np.column_stack(
                [batch[k] for k in ("controls", "head_entropy", "head_prompt_mass")]
            ),
            "topology": batch["topology"],
        }
        for key, x in matrices.items():
            blocks.setdefault(key, []).append(x.astype(np.float32))
    return {k: np.vstack(parts) for k, parts in blocks.items()}, metadata


def gram(x, train):
    # Center and scale columns using training rows only. The kernel sum implements
    # ridge on the concatenated feature columns, with a single shared penalty.
    z = StandardScaler().fit(x[train]).transform(x).astype(np.float64)
    return z @ z[train].T


def run_fold(blocks, metadata, family, plan):
    parts, families, groups, tasks, labels = map(np.array, zip(*metadata, strict=True))
    masks = {
        "train": (families != family) & (parts == "train"),
        "validation": (families != family) & (parts == "validation"),
        "test": families == family,
    }
    counts = {
        part: [len(set(groups[rows & (labels == y)])) for y in (0, 1)]
        for part, rows in masks.items()
    }
    if any(
        set(groups[masks[a]]) & set(groups[masks[b]])
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))
    ):
        raise ValueError("task groups overlap across fold partitions")
    test_tasks = [len(set(tasks[masks["test"] & (labels == y)])) for y in (0, 1)]
    eligibility = dict(test_tasks=test_tasks, task_groups=counts)
    if min(test_tasks) < MIN_TASKS or min(counts["train"] + counts["validation"]) == 0:
        return dict(status="skipped", **eligibility)
    train, val, test = masks.values()
    controls = gram(blocks["controls"], train)
    topology = gram(blocks["topology"], train)
    best = {}
    y = labels[train] - labels[train].mean()
    for layer in plan["config"]["layers"]:
        base = controls + gram(blocks[layer], train)
        for arm, kernel in (("without", base), ("with", base + topology)):
            # Diagonalize once for the whole penalty path. Eigenvalues of the
            # centered training Gram matrix are nonnegative up to roundoff.
            values, vectors = eigh(kernel[train])
            projected = vectors.T @ y
            for penalty in plan["config"]["C"]:
                # Mean squared error + penalty * squared weight norm.
                coef = vectors @ (projected / (values + len(y) * penalty))
                validation_auc = auroc(labels[val], kernel[val] @ coef)
                if arm not in best or validation_auc > best[arm]["validation_auc"]:
                    best[arm] = dict(
                        layer=layer,
                        penalty=penalty,
                        validation_auc=validation_auc,
                        scores=kernel[test] @ coef,
                    )
    seed = plan["config"]["seed"]
    scores = {arm: fit.pop("scores") for arm, fit in best.items()}
    points, draws = bootstrap_draws(
        labels[test], scores, groups[test], n_resamples=SAMPLES, seed=seed
    )
    points["gap"] = points["with"] - points["without"]
    draws["gap"] = draws["with"] - draws["without"]
    return dict(
        status="fitted",
        **eligibility,
        selected=best,
        n_test=int(test.sum()),
        results={k: asdict(interval(v, draws[k], seed=seed)) for k, v in points.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "features", "responses", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    plan = read_plan(args.plan)
    blocks, metadata = load_dataset(plan, args.features, args.responses)
    result = dict(
        plan_hash=plan["hash"],
        responses_sha256=hash_file(args.responses),
        target=TARGET,
        minimum_test_tasks_per_label=MIN_TASKS,
        families={},
    )
    for family in sorted({row[1] for row in metadata}):
        fold = run_fold(blocks, metadata, family, plan)
        result["families"][family] = fold
        print(family, fold["status"], flush=True)
    atomic_write_json(args.out, result)


if __name__ == "__main__":
    main()
