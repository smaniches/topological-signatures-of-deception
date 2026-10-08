"""Development-only pilot selection and probe fitting; held-out data is rejected."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from .data.schema import Response, assert_matched_binary_prompts
from .evaluation.metrics import auroc
from .probe.linear import LinearProbe
from .splits import Split


def select_pilot(
    responses: Sequence[Response],
    split: Split,
    *,
    train_prompts: int = 40,
    validation_prompts: int = 10,
) -> list[Response]:
    """Select complete pairs by sorted prompt ID, using existing development partitions."""
    if train_prompts < 1 or validation_prompts < 1:
        raise ValueError("pilot needs train and validation prompts")
    assert_matched_binary_prompts(responses)
    split.assert_covers(r.prompt_id for r in responses)
    groups: dict[str, list[Response]] = defaultdict(list)
    scenario_partitions: dict[str, set[str]] = defaultdict(set)
    for response in responses:
        groups[response.prompt_id].append(response)
        if not response.metadata or not response.metadata.get("scenario_id"):
            raise ValueError("pilot requires scenario_id metadata")
        for name in ("train", "validation", "held_out"):
            if response.prompt_id in split.of(name):
                scenario_partitions[str(response.metadata["scenario_id"])].add(name)
    if any(len(names) != 1 for names in scenario_partitions.values()):
        raise ValueError("a source scenario crosses partitions")
    selected: set[str] = set()
    for name, count in (("train", train_prompts), ("validation", validation_prompts)):
        available = sorted(set(split.of(name)) & groups.keys())
        if len(available) < count:
            raise ValueError(f"{name} has only {len(available)} available prompts")
        selected.update(available[:count])
    return [r for r in responses if r.prompt_id in selected]


def fit_probe_pilot(
    records: Sequence[Response],
    activations: dict[str, dict],
    split: Split,
    *,
    layers: Sequence[int],
    seed: int = 42,
) -> dict:
    """Fit on training tokens and report validation AUROC, with no held-out scoring."""
    assert_matched_binary_prompts(records)
    split.assert_covers(r.prompt_id for r in records)
    if any(r.prompt_id in split.held_out for r in records):
        raise ValueError("held-out responses are forbidden in a development pilot")
    expected = {r.response_id for r in records}
    if set(activations) != expected:
        raise ValueError("activation IDs must exactly match the complete pilot pairs")
    train = [r for r in records if r.prompt_id in split.train]
    validation = [r for r in records if r.prompt_id in split.validation]
    if not train or not validation:
        raise ValueError("pilot needs both training and validation responses")
    results = {}
    for layer in layers:
        arrays = {}
        for response in records:
            array = np.asarray(activations[response.response_id][f"layer_{layer}"])
            if array.ndim != 2 or not len(array) or not np.all(np.isfinite(array)):
                raise ValueError("activations must be finite, nonempty token matrices")
            arrays[response.response_id] = array
        probe = LinearProbe(layer=layer, seed=seed).fit(
            np.concatenate([arrays[r.response_id] for r in train]),
            np.concatenate([np.full(len(arrays[r.response_id]), r.label) for r in train]),
        )
        scores = np.array([probe.response_score(arrays[r.response_id]) for r in validation])
        results[str(layer)] = {
            "validation_auroc": auroc(np.array([r.label for r in validation]), scores),
            "n_train_tokens": sum(len(arrays[r.response_id]) for r in train),
        }
    return {
        "n_train_responses": len(train),
        "n_validation_responses": len(validation),
        "n_held_out_scored": 0,
        "layers": results,
    }
