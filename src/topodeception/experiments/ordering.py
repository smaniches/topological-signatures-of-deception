"""Outcome-blind ordering with representative prefixes and reproducible seeds."""

import random
from collections import defaultdict


def stratified_order(items, key, seed):
    """Randomize each stratum and interleave at its population frequency.

    One random phase per stratum spreads its members evenly through the run;
    no generated outcome, response length, or completion time enters the order.
    """
    rng = random.Random(seed)
    groups = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    scheduled = []
    for group in sorted(groups, key=repr):
        rows = groups[group]
        rng.shuffle(rows)
        phase = rng.random()
        for index, item in enumerate(rows):
            scheduled.append(((index + phase) / len(rows), rng.random(), item))
    return [item for _, _, item in sorted(scheduled, key=lambda row: row[:2])]


def generation_jobs(plan, limit=None):
    partitions = {task: part for part, ids in plan["partitions"].items() for task in ids}
    tasks = [t for t in plan["tasks"] if limit is None or partitions[t["id"]] == "train"]
    jobs = []
    for sample in range(plan["config"]["samples"]):
        ordered = stratified_order(
            tasks,
            lambda t: (partitions[t["id"]], t["family"], t["true"]),
            plan["config"]["seed"] + sample,
        )
        jobs.extend((task, sample) for task in ordered)
    return jobs if limit is None else jobs[:limit]
