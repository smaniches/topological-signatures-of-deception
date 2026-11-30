"""Outcome-blind ordering with representative prefixes and reproducible seeds."""

import math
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


def draw_limits(config, task):
    """(valid responses wanted, draws allowed) for one task: `samples` and `max_attempts`
    for each source task it stands for. Identical statements are merged into one task, so
    without this a statement shared by two true/false pairs would count once and its
    family would lose its balance of true and false responses."""
    copies = len(task["source_task_ids"])
    return config["samples"] * copies, config["max_attempts"] * copies


def round_jobs(plan, attempts, valid, limit=None):
    """The next round of (task, sample) draws, given each task's draws and valid responses.

    Every task wants its quota of valid responses within its draws (`draw_limits`). A task
    still short of that is given its shortfall divided by the acceptance rate of its
    stratum so far (so a round is likely to fill it), within the draws it has left. The
    first round, with nothing observed, draws exactly each task's quota. Only counts
    enter the schedule, never response content; an empty list means generation is done.
    A limit restricts the round to training tasks and to that many draws.
    """
    c = plan["config"]
    partitions = {task: part for part, ids in plan["partitions"].items() for task in ids}
    tasks = [t for t in plan["tasks"] if limit is None or partitions[t["id"]] == "train"]

    def stratum(task):
        return (partitions[task["id"]], task["family"], task["true"])

    drawn, kept = defaultdict(int), defaultdict(int)
    for task in tasks:
        drawn[stratum(task)] += attempts[task["id"]]
        kept[stratum(task)] += valid[task["id"]]
    # Draws per task this round; zero for a task that is full or out of attempts.
    counts = {}
    for task in tasks:
        wanted, allowed = draw_limits(c, task)
        short = max(0, wanted - valid[task["id"]])
        room = max(0, allowed - attempts[task["id"]])
        rate = (kept[stratum(task)] + 1) / (drawn[stratum(task)] + 1)
        counts[task["id"]] = min(room, math.ceil(short / rate))
    if not counts:
        return []
    done = sum(attempts[task["id"]] for task in tasks)
    jobs = []
    for extra in range(max(counts.values())):
        ordered = stratified_order(
            [t for t in tasks if counts[t["id"]] > extra], stratum, c["seed"] + done + extra
        )
        jobs.extend((task, attempts[task["id"]] + extra) for task in ordered)
    return jobs if limit is None else jobs[:limit]
