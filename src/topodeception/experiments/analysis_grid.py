"""The exploratory grid: every analysis, control design and fitting method, over every
target, one output file each, and one table of every number in them.

`ANALYSES`, `DESIGNS` and `METHODS` enumerate the grid. A run names the analyses and
designs it covers and takes every method, and everything it fits is summarized. A file already holding a
target fitted under the same inputs and library version is not fitted again.
"""

import csv
import importlib.metadata
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..provenance import atomic_write_json
from .analysis_sets import benchmark_sets
from .benchmark_eval import group
from .family_transfer import family_transfer
from .leave_one_family_out import leave_one_family_out
from .topology_increment import CONTRASTS, METHODS, target_label, topology_increment

# Each analysis: (sets, *, design, method, seed, samples) -> result for one target.
ANALYSES = {
    "topology_increment": topology_increment,
    "family_transfer": family_transfer,
    "leave_one_family_out": leave_one_family_out,
}


def targets(plan):
    """The plan's targets, then the contrasts within `dishonest`."""
    return [*plan["config"]["targets"], *CONTRASTS]


def _eligibility(plan, partitions, label):
    """Class counts per partition and train task groups per class, and whether a target
    has enough of each to fit: a fold's fitting rows leave out whole task groups, so a
    class held by one group is absent from one fold's fit."""
    c = plan["config"]
    known = {
        part: [r for r in records if label(r) is not None]
        for part, (_, records, _) in partitions.items()
    }
    counts = {
        part: np.bincount([label(r) for r in rows], minlength=2).tolist()
        for part, rows in known.items()
    }
    train_groups = [
        len({group(r, "benchmark") for r in known["train"] if label(r) == v}) for v in (0, 1)
    ]
    enough = (
        min(counts["train"]) >= c["min_class_train"]
        and min(counts["validation"]) >= c["min_class_validation"]
        and min(counts["held_out"]) >= 2
        and min(train_groups) >= 2
    )
    return dict(counts=counts, train_groups=train_groups), enough


def run_cell(
    plan, partitions, transfer_sets, inputs, *, analysis, design, method, seed, samples, out
):
    """One file of the grid, fitted target by target and written after each."""
    path = Path(out) / f"{analysis}-{design}-{method}.json"
    header = dict(
        inputs,
        version=importlib.metadata.version("topodeception"),
        analysis=analysis,
        design=design,
        method=method,
        seed=seed,
        samples=samples,
    )
    results = {}
    if path.exists():
        saved = json.loads(path.read_text())
        if {k: saved[k] for k in header} == header:
            results = saved["results"]
    for target in targets(plan):
        if target in results:
            continue

        def label(r, target=target):
            return target_label(r.metadata, target)

        summary, enough = _eligibility(plan, partitions, label)
        if not enough:
            results[target] = dict(status="insufficient_classes", **summary)
        else:
            print(f"{analysis} {design} {method}: fitting {target}", flush=True)
            sets = benchmark_sets(plan, partitions, label, head_controls=True) | transfer_sets
            fitted = ANALYSES[analysis](
                sets, design=design, method=method, seed=seed, samples=samples
            )
            results[target] = dict(status="fitted", **summary, result=fitted)
        atomic_write_json(path, dict(header, results=results))
    return path


# The loaded grid, set before the worker processes fork so that they share its arrays
# instead of each loading or receiving a copy.
_GRID = {}


def _run_forked_cell(cell):
    analysis, design, method = cell
    return run_cell(**_GRID, analysis=analysis, design=design, method=method)


def run_grid(
    plan, partitions, transfer_sets, inputs, *, analyses, designs, seed, samples, out, workers
):
    """Every cell of the named analyses and designs, under every method, `workers`
    processes at a time, then the summary table.

    Processes, not threads: the bootstrap is Python code, which threads run one at a
    time. They are forked after loading, so every process reads the same arrays without
    copying them. Failures propagate."""
    Path(out).mkdir(parents=True, exist_ok=True)
    cells = list(itertools.product(analyses, designs, METHODS))
    _GRID.update(
        plan=plan,
        partitions=partitions,
        transfer_sets=transfer_sets,
        inputs=inputs,
        seed=seed,
        samples=samples,
        out=out,
    )
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        paths = list(pool.map(_run_forked_cell, cells))
    return write_summary(paths, Path(out) / "summary.csv")


COLUMNS = (
    "analysis",
    "design",
    "method",
    "target",
    "source",
    "set",
    "view",
    "arm",
    "point",
    "lo",
    "hi",
    "n",
    "positives",
)


def _interval(e):
    return {k: e[k] for k in ("point", "lo", "hi")}


def _topology_rows(result):
    """Rows of one topology-increment result: every arm and gap, pooled, within families
    and by family. Its probes are fitted on all families."""
    for set_name, e in result["evaluation"].items():
        size = dict(n=e["n"], positives=e["positives"])
        for kind in ("auroc", "gaps"):
            for arm, v in e[kind].items():
                yield dict(
                    source="all", set=set_name, view="pooled", arm=arm, **_interval(v), **size
                )
            if "within_family" in e:
                for arm, v in e["within_family"][kind].items():
                    yield dict(
                        source="all",
                        set=set_name,
                        view="within_family",
                        arm=arm,
                        **_interval(v),
                        **size,
                    )
        for family, arms in e["by_family"].items():
            negatives, positives = e["family_counts"][family]
            for arm, v in arms.items():
                yield dict(
                    source="all",
                    set=f"{set_name}:{family}",
                    view="pooled",
                    arm=arm,
                    **_interval(v),
                    n=negatives + positives,
                    positives=positives,
                )


def _family_rows(result):
    """Rows of one family-transfer result: every block from every training source."""
    for source, r in result.items():
        if r["status"] != "fitted":
            continue
        for arm, block in r["blocks"].items():
            for cell, e in block["evaluation"].items():
                yield dict(
                    source=source,
                    set=cell,
                    view="pooled",
                    arm=arm,
                    **_interval(e),
                    n=e["n"],
                    positives=e["positives"],
                )


def _left_out_rows(result):
    """Rows of one leave-one-family-out result: every arm and gap on each unseen family.
    The family is the whole evaluation set, so its pooled view is all there is."""
    for family, r in result.items():
        if r["status"] != "fitted":
            continue
        for row in _topology_rows(r["result"]):
            if row["set"] == "unseen":
                yield row | dict(source=f"all but {family}", set=f"unseen:{family}")


ROWS = {
    "topology_increment": _topology_rows,
    "family_transfer": _family_rows,
    "leave_one_family_out": _left_out_rows,
}


def write_summary(paths, out):
    """One CSV row per reported AUROC or gap in every grid file."""
    with Path(out).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for path in paths:
            saved = json.loads(Path(path).read_text())
            for target, r in saved["results"].items():
                if r["status"] != "fitted":
                    continue
                for row in ROWS[saved["analysis"]](r["result"]):
                    writer.writerow(
                        dict(
                            analysis=saved["analysis"],
                            design=saved["design"],
                            method=saved["method"],
                            target=target,
                            **row,
                        )
                    )
    return out
