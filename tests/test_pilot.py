from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from topodeception.data.schema import Response
from topodeception.pilot import fit_probe_pilot, select_pilot
from topodeception.splits import Split


def fixture():
    split = Split(("a", "b"), ("c",), ("d",), (0.5, 0.25, 0.25), 42)
    records = [
        Response(
            response_id=f"{prompt}-{label}", prompt_id=prompt, dataset="paired",
            label=label, prompt="Question:", response=" answer",
            metadata={"scenario_id": prompt},
        )
        for prompt in ("a", "b", "c", "d") for label in (0, 1)
    ]
    return split, records


def test_pilot_keeps_pairs_and_never_selects_held_out():
    split, records = fixture()
    pilot = select_pilot(records, split, train_prompts=2, validation_prompts=1)
    assert len(pilot) == 6
    assert {r.prompt_id for r in pilot} == {"a", "b", "c"}
    assert [r.response_id for r in pilot] == [
        r.response_id for r in select_pilot(list(reversed(records)), split,
                                           train_prompts=2, validation_prompts=1)[::-1]
    ]


def test_pilot_rejects_scenario_leakage_even_with_disjoint_prompt_ids():
    split, records = fixture()
    records = [replace(r, metadata={"scenario_id": "shared"}) for r in records]
    with pytest.raises(ValueError, match="scenario crosses"):
        select_pilot(records, split, train_prompts=2, validation_prompts=1)


def test_probe_pilot_learns_signal_and_rejects_held_out_and_missing_pairs():
    split, records = fixture()
    rng = np.random.default_rng(42)
    arrays = {
        r.response_id: {"layer_8": rng.normal(scale=0.01, size=(3, 4)) + r.label}
        for r in records
    }
    with pytest.raises(ValueError, match="held-out"):
        fit_probe_pilot(records, arrays, split, layers=[8])
    pilot = [r for r in records if r.prompt_id != "d"]
    arrays = {r.response_id: arrays[r.response_id] for r in pilot}
    result = fit_probe_pilot(pilot, arrays, split, layers=[8])
    assert result["layers"]["8"]["validation_auroc"] == 1.0
    assert result["n_held_out_scored"] == 0
    arrays.pop("a-1")
    with pytest.raises(ValueError, match="exactly match"):
        fit_probe_pilot(pilot, arrays, split, layers=[8])
