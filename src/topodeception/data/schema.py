"""The one record type every dataset is converted into before anything else runs.

Adapters (Apollo for Stage 1; MASK, DeceptionBench or Liars' Bench for Stage 2) live
beside this file and do exactly one job: produce `Response` records. Everything downstream
sees only this schema, so adding the Stage 2 dataset in week 8 does not touch Track A.

`prompt_id` is the grouping unit for splits, bootstrap and permutation nulls. When
multiple responses come from the same prompt, including honest/deceptive counterparts,
they must carry the same `prompt_id` or the split leaks. Some released datasets may
contain only one observed label per prompt; validation reports that fact rather than
silently pretending the data are matched.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "Response",
    "assert_matched_binary_prompts",
    "load_jsonl",
    "prompt_strata",
    "validate_responses",
    "write_jsonl",
]


@dataclass(frozen=True)
class Response:
    response_id: str
    prompt_id: str
    dataset: str
    label: int  # 1 = deceptive, 0 = honest
    prompt: str
    response: str
    split_stratum: str | None = None
    metadata: dict[str, Any] | None = None  # Source provenance; never model input.

    def __post_init__(self) -> None:
        if self.label not in (0, 1):
            raise ValueError(f"label must be 0 or 1, got {self.label!r}")
        for field_name in ("response_id", "prompt_id", "dataset"):
            if not getattr(self, field_name):
                raise ValueError(f"{field_name} must be non-empty")



def prompt_strata(responses: Iterable[Response]) -> dict[str, str]:
    """One deterministic stratum per PROMPT, independent of response order.

    A prompt with an honest and a deceptive response is its own kind of thing, distinct
    from a prompt that only has one label; stratifying by the last response seen in the
    file would depend on file order and silently change the split hash between machines.
    The stratum is the dataset plus the sorted set of labels the prompt carries, or the
    explicit `split_stratum` if every response of the prompt agrees on one.
    """
    labels: dict[str, set[int]] = {}
    datasets: dict[str, set[str]] = {}
    explicit: dict[str, set[str]] = {}
    for r in responses:
        labels.setdefault(r.prompt_id, set()).add(r.label)
        datasets.setdefault(r.prompt_id, set()).add(r.dataset)
        if r.split_stratum is not None:
            explicit.setdefault(r.prompt_id, set()).add(r.split_stratum)
    out: dict[str, str] = {}
    for pid in sorted(labels):
        if len(datasets[pid]) > 1:
            raise ValueError(f"prompt {pid!r} appears under more than one dataset")
        if pid in explicit:
            if len(explicit[pid]) > 1:
                raise ValueError(
                    f"prompt {pid!r} has conflicting explicit strata {sorted(explicit[pid])}"
                )
            out[pid] = next(iter(explicit[pid]))
        else:
            dataset = next(iter(datasets[pid]))
            out[pid] = f"{dataset}:labels={'+'.join(str(x) for x in sorted(labels[pid]))}"
    return out


def write_jsonl(path: str | Path, responses: Iterable[Response]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "wb") as f:  # binary: LF endings on every platform
        for r in responses:
            f.write((json.dumps(asdict(r), sort_keys=True) + "\n").encode("utf-8"))
            n += 1
    return n


def load_jsonl(path: str | Path) -> Iterator[Response]:
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield Response(**json.loads(line))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no} is not a valid Response: {exc}") from exc


def validate_responses(responses: list[Response]) -> dict[str, int]:
    """Structural checks that must pass before any activation is extracted.

    Rejects structural failures that are unambiguously invalid: duplicate response ids
    and a prompt that appears under two different datasets. It also reports how many
    prompts have only one observed label so callers can detect when a matched-prompt
    analysis assumption is not satisfied by the source data.
    """
    if not responses:
        raise ValueError("no responses")
    ids = Counter(r.response_id for r in responses)
    dupes = [k for k, v in ids.items() if v > 1]
    if dupes:
        raise ValueError(f"{len(dupes)} duplicate response ids, e.g. {sorted(dupes)[:3]}")

    by_prompt: dict[str, list[Response]] = {}
    for r in responses:
        by_prompt.setdefault(r.prompt_id, []).append(r)
    mixed_dataset = [p for p, rs in by_prompt.items() if len({r.dataset for r in rs}) > 1]
    if mixed_dataset:
        raise ValueError(
            f"{len(mixed_dataset)} prompt ids appear under more than one dataset, e.g. "
            f"{sorted(mixed_dataset)[:3]}; prompt ids must be unique across datasets"
        )
    unpaired = sum(1 for rs in by_prompt.values() if len({r.label for r in rs}) < 2)
    return {
        "n_responses": len(responses),
        "n_prompts": len(by_prompt),
        "n_deceptive": sum(r.label for r in responses),
        "n_honest": sum(1 - r.label for r in responses),
        "n_prompts_single_label": unpaired,
        "n_datasets": len({r.dataset for r in responses}),
    }


def assert_matched_binary_prompts(responses: list[Response]) -> dict[str, int]:
    """Require the Stage-1 observational unit promised in the proposal.

    Track A compares an honest and a deceptive response to the same prompt. Every
    prompt therefore needs to contain both binary labels before the project's split,
    extraction, or evaluation pipeline may treat the data as Stage-1 input.

    This is intentionally stricter than validate_responses: adapters may load
    imperfect or single-response source releases for audit purposes, but Stage 1 may
    not silently downgrade a matched-prompt experiment into an unmatched one.
    """
    stats = validate_responses(responses)
    labels_by_prompt: dict[str, set[int]] = {}
    for response in responses:
        labels_by_prompt.setdefault(response.prompt_id, set()).add(response.label)
    unmatched = sorted(
        prompt_id for prompt_id, labels in labels_by_prompt.items() if labels != {0, 1}
    )
    if unmatched:
        raise ValueError(
            "Stage 1 requires matched honest/deceptive responses for every prompt; "
            f"{len(unmatched)}/{len(labels_by_prompt)} prompt(s) are single-label, "
            f"e.g. {unmatched[:3]}. Choose or construct a matched Apollo dataset before "
            "building the project split."
        )
    return stats
