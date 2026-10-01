"""The one committed prompt-disjoint partition.

Protocol: prompts are partitioned once into train / validation / held-out, stratified by
source dataset and label, with a fixed seed. The partition is written to disk, its hash
goes in every results table, and nothing is scored on a prompt that contributed to
training, head selection, or threshold choice.

The grouping unit is the prompt, never the response: one prompt yields an honest and a
deceptive response, and putting those on opposite sides of a split is the leak this
module exists to prevent.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .provenance import atomic_write_json, hash_json

SPLIT_NAMES = ("train", "validation", "held_out")


@dataclass(frozen=True)
class Split:
    """An immutable assignment of prompt ids to the three sets."""

    train: tuple[str, ...]
    validation: tuple[str, ...]
    held_out: tuple[str, ...]
    fractions: tuple[float, float, float]
    seed: int

    def __post_init__(self) -> None:
        sets = [set(getattr(self, name)) for name in SPLIT_NAMES]
        for i, a in enumerate(sets):
            for j, b in enumerate(sets[i + 1 :], start=i + 1):
                overlap = a & b
                if overlap:
                    raise ValueError(
                        f"{SPLIT_NAMES[i]} and {SPLIT_NAMES[j]} share "
                        f"{len(overlap)} prompt ids, e.g. {sorted(overlap)[:3]}"
                    )
        for name, ids in zip(SPLIT_NAMES, [self.train, self.validation, self.held_out], strict=True):
            if len(set(ids)) != len(ids):
                raise ValueError(f"{name} contains duplicate prompt ids")

    @property
    def hash(self) -> str:
        """The number that goes in every results table."""
        return hash_json(
            {
                "train": sorted(self.train),
                "validation": sorted(self.validation),
                "held_out": sorted(self.held_out),
            }
        )

    def of(self, name: str) -> tuple[str, ...]:
        if name not in SPLIT_NAMES:
            raise KeyError(f"unknown split {name!r}; expected one of {SPLIT_NAMES}")
        return getattr(self, name)

    def mask(self, prompt_ids: Sequence[str], name: str) -> np.ndarray:
        """Boolean mask selecting the rows of `prompt_ids` that belong to split `name`."""
        member = set(self.of(name))
        return np.fromiter((p in member for p in prompt_ids), dtype=bool, count=len(prompt_ids))

    def assert_covers(self, prompt_ids: Iterable[str]) -> None:
        """Every prompt in the data must be assigned, or a silent subset is being scored."""
        assigned = set(self.train) | set(self.validation) | set(self.held_out)
        missing = set(prompt_ids) - assigned
        if missing:
            raise ValueError(
                f"{len(missing)} prompt ids are not in the split, e.g. {sorted(missing)[:3]}. "
                "Rebuild the split or filter the data; do not score unassigned prompts."
            )

    def to_json(self, path: str | Path) -> str:
        atomic_write_json(
            path,
            {
                "hash": self.hash,
                "seed": self.seed,
                "fractions": list(self.fractions),
                "sizes": {name: len(self.of(name)) for name in SPLIT_NAMES},
                "train": sorted(self.train),
                "validation": sorted(self.validation),
                "held_out": sorted(self.held_out),
            },
        )
        return self.hash

    @classmethod
    def from_json(cls, path: str | Path) -> Split:
        import json

        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        split = cls(
            train=tuple(raw["train"]),
            validation=tuple(raw["validation"]),
            held_out=tuple(raw["held_out"]),
            fractions=tuple(raw["fractions"]),
            seed=int(raw["seed"]),
        )
        if split.hash != raw["hash"]:
            raise ValueError(
                f"split file {path} has hash {raw['hash']} but its contents hash to "
                f"{split.hash}; the file was edited by hand"
            )
        return split


def build_split(
    prompt_ids: Sequence[str],
    strata: Mapping[str, str] | None = None,
    *,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
) -> Split:
    """Partition prompt ids, stratified by `strata[prompt_id]` when given.

    Deterministic in (prompt_ids as a set, strata, fractions, seed): the input order does
    not change the result, because ids are sorted before shuffling. Two people who run
    this on the same data get the same hash, which is the point.

    Stratum labels should encode everything the split must balance, typically
    f"{source_dataset}:{label}".
    """
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {fractions} summing to {sum(fractions)}")
    if any(f < 0 for f in fractions):
        raise ValueError(f"fractions must be non-negative, got {fractions}")

    unique = sorted(set(prompt_ids))
    if len(unique) != len(prompt_ids):
        raise ValueError(
            f"prompt_ids contains {len(prompt_ids) - len(unique)} duplicates; pass unique "
            "prompt ids, one per prompt, not one per response"
        )
    if strata is None:
        strata = dict.fromkeys(unique, "all")
    missing = [p for p in unique if p not in strata]
    if missing:
        raise KeyError(f"{len(missing)} prompt ids have no stratum, e.g. {missing[:3]}")

    by_stratum: dict[str, list[str]] = defaultdict(list)
    for pid in unique:
        by_stratum[strata[pid]].append(pid)

    rng = np.random.default_rng(seed)
    buckets: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    # Sorted iteration so the assignment does not depend on dict construction order.
    for stratum in sorted(by_stratum):
        members = np.array(by_stratum[stratum], dtype=object)
        order = rng.permutation(len(members))
        members = members[order]
        n = len(members)
        n_train = round(fractions[0] * n)
        n_val = round(fractions[1] * n)
        # Any rounding remainder lands in held_out, which only ever makes the held-out set
        # larger; it never borrows from it.
        n_train = min(n_train, n)
        n_val = min(n_val, n - n_train)
        buckets["train"].extend(members[:n_train].tolist())
        buckets["validation"].extend(members[n_train : n_train + n_val].tolist())
        buckets["held_out"].extend(members[n_train + n_val :].tolist())

    return Split(
        train=tuple(sorted(buckets["train"])),
        validation=tuple(sorted(buckets["validation"])),
        held_out=tuple(sorted(buckets["held_out"])),
        fractions=fractions,
        seed=seed,
    )


def build_grouped_split(
    prompt_ids: Sequence[str],
    groups: Mapping[str, str],
    strata: Mapping[str, str] | None = None,
    *,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
) -> Split:
    """Partition prompts while keeping every prompt in the same group together.

    ``groups`` maps prompt_id -> group_id. Stage 1 uses Apollo ``scenario_id`` as the
    group, which guarantees that an honest/deceptive pair and any repeated rendering of
    the same scenario cannot cross train/validation/held-out.

    Stratification is defined at the group level. If prompts in one group disagree on
    their stratum, the split is rejected rather than choosing one implicitly.
    """
    unique = sorted(set(prompt_ids))
    if len(unique) != len(prompt_ids):
        raise ValueError(
            f"prompt_ids contains {len(prompt_ids) - len(unique)} duplicates; pass unique "
            "prompt ids, one per prompt, not one per response"
        )
    missing_groups = [prompt_id for prompt_id in unique if prompt_id not in groups]
    if missing_groups:
        raise KeyError(
            f"{len(missing_groups)} prompt ids have no group, e.g. {missing_groups[:3]}"
        )

    members_by_group: dict[str, list[str]] = defaultdict(list)
    for prompt_id in unique:
        members_by_group[groups[prompt_id]].append(prompt_id)

    group_strata: dict[str, str] | None = None
    if strata is not None:
        missing_strata = [prompt_id for prompt_id in unique if prompt_id not in strata]
        if missing_strata:
            raise KeyError(
                f"{len(missing_strata)} prompt ids have no stratum, e.g. {missing_strata[:3]}"
            )
        group_strata = {}
        for group_id, members in sorted(members_by_group.items()):
            values = {strata[prompt_id] for prompt_id in members}
            if len(values) != 1:
                raise ValueError(
                    f"group {group_id!r} contains prompts from conflicting strata "
                    f"{sorted(values)}"
                )
            group_strata[group_id] = next(iter(values))

    grouped = build_split(
        sorted(members_by_group),
        group_strata,
        fractions=fractions,
        seed=seed,
    )

    def expand(group_ids: Sequence[str]) -> tuple[str, ...]:
        return tuple(
            sorted(
                prompt_id
                for group_id in group_ids
                for prompt_id in members_by_group[group_id]
            )
        )

    return Split(
        train=expand(grouped.train),
        validation=expand(grouped.validation),
        held_out=expand(grouped.held_out),
        fractions=fractions,
        seed=seed,
    )
