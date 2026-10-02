"""The split is the leak surface. These tests are the reason it is one object, not a slice."""

from __future__ import annotations

import pytest

from topodeception.splits import Split, build_split


def ids(n: int, prefix: str = "p") -> list[str]:
    return [f"{prefix}{i:04d}" for i in range(n)]


def test_partition_is_disjoint_and_complete():
    s = build_split(ids(500), seed=1)
    assert set(s.train) | set(s.validation) | set(s.held_out) == set(ids(500))
    assert not (set(s.train) & set(s.validation))
    assert not (set(s.train) & set(s.held_out))
    assert not (set(s.validation) & set(s.held_out))


def test_input_order_does_not_change_the_split():
    """Two people running this on the same prompts must get the same hash."""
    a = build_split(ids(300), seed=7)
    b = build_split(list(reversed(ids(300))), seed=7)
    assert a.hash == b.hash


def test_seed_changes_the_split():
    assert build_split(ids(300), seed=1).hash != build_split(ids(300), seed=2).hash


def test_stratification_is_respected():
    prompts = ids(400)
    strata = {p: f"apollo:{i % 2}" for i, p in enumerate(prompts)}
    s = build_split(prompts, strata, fractions=(0.5, 0.25, 0.25), seed=3)
    for name in ("train", "validation", "held_out"):
        members = s.of(name)
        positives = sum(strata[p].endswith("1") for p in members)
        assert abs(positives / len(members) - 0.5) < 0.05, f"{name} lost its balance"


def test_hash_is_stable_across_processes():
    """The hash must not depend on PYTHONHASHSEED; it goes in published tables."""
    s = build_split(ids(50), seed=11)
    assert s.hash == build_split(ids(50), seed=11).hash
    assert len(s.hash) == 32


def test_overlapping_split_is_rejected_at_construction():
    with pytest.raises(ValueError, match="share"):
        Split(train=("a", "b"), validation=("b",), held_out=("c",), fractions=(0.5, 0.25, 0.25), seed=0)


def test_duplicate_prompt_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicates"):
        build_split(["a", "b", "a"])


def test_assert_covers_catches_unassigned_prompts():
    s = build_split(ids(20))
    s.assert_covers(ids(20))
    with pytest.raises(ValueError, match="not in the split"):
        s.assert_covers([*ids(20), "stranger"])


def test_mask_selects_the_right_rows():
    s = build_split(ids(40), seed=5)
    # Two responses per prompt, as in the real data.
    rows = [p for p in ids(40) for _ in range(2)]
    mask = s.mask(rows, "held_out")
    assert mask.sum() == 2 * len(s.held_out)
    assert {rows[i] for i in range(len(rows)) if mask[i]} == set(s.held_out)


def test_roundtrip_through_json_and_tamper_detection(tmp_path):
    s = build_split(ids(60), seed=9)
    path = tmp_path / "split.json"
    s.to_json(path)
    assert Split.from_json(path).hash == s.hash

    import json

    raw = json.loads(path.read_text())
    raw["train"].append(raw["held_out"].pop())  # a hand edit that moves a prompt
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="edited by hand"):
        Split.from_json(path)


def test_fractions_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        build_split(ids(10), fractions=(0.5, 0.2, 0.2))


def test_prompt_stratum_does_not_depend_on_response_order():
    """Regression: the old per-response stratum took whichever response came last."""
    from topodeception.data.schema import Response, prompt_strata

    rs = []
    for i in range(30):
        for lab in (0, 1):
            rs.append(
                Response(
                    response_id=f"r{i}_{lab}", prompt_id=f"p{i:03d}", dataset="apollo",
                    label=lab, prompt="q", response="a",
                )
            )
    rs.append(Response(response_id="solo", prompt_id="p999", dataset="apollo", label=1, prompt="q", response="a"))
    forward = prompt_strata(rs)
    reversed_ = prompt_strata(list(reversed(rs)))
    rng = __import__("numpy").random.default_rng(0)
    shuffled = prompt_strata([rs[i] for i in rng.permutation(len(rs))])
    assert forward == reversed_ == shuffled
    assert forward["p000"] == "apollo:labels=0+1"
    assert forward["p999"] == "apollo:labels=1"
    prompts = sorted(forward)
    hashes = {build_split(prompts, s, seed=3).hash for s in (forward, reversed_, shuffled)}
    assert len(hashes) == 1


def test_prompt_stratum_rejects_conflicting_explicit_strata():
    from topodeception.data.schema import Response, prompt_strata

    rs = [
        Response(response_id="a", prompt_id="p", dataset="d", label=0, prompt="q", response="x", split_stratum="s1"),
        Response(response_id="b", prompt_id="p", dataset="d", label=1, prompt="q", response="y", split_stratum="s2"),
    ]
    with pytest.raises(ValueError, match="conflicting"):
        prompt_strata(rs)


def test_stage1_requires_both_labels_for_every_prompt():
    from topodeception.data.schema import Response, assert_matched_binary_prompts

    matched = [
        Response(
            response_id=f"r{i}_{label}",
            prompt_id=f"p{i}",
            dataset="apollo",
            label=label,
            prompt="q",
            response=f"a{label}",
        )
        for i in range(4)
        for label in (0, 1)
    ]
    stats = assert_matched_binary_prompts(matched)
    assert stats["n_prompts_single_label"] == 0

    unmatched = [
        *matched,
        Response(
            response_id="solo",
            prompt_id="p_solo",
            dataset="apollo",
            label=1,
            prompt="q",
            response="a",
        ),
    ]
    with pytest.raises(ValueError, match="matched honest/deceptive"):
        assert_matched_binary_prompts(unmatched)


def test_grouped_split_keeps_pairs_and_scenarios_together():
    from topodeception.splits import build_grouped_split

    prompts = [f"p{i}_{j}" for i in range(30) for j in range(2)]
    groups = {prompt_id: prompt_id.rsplit("_", 1)[0] for prompt_id in prompts}
    strata = {prompt_id: "apollo:labels=0+1" for prompt_id in prompts}
    split = build_grouped_split(prompts, groups, strata, seed=17)

    location = {}
    for name in ("train", "validation", "held_out"):
        for prompt_id in split.of(name):
            location[prompt_id] = name

    for group_id in sorted(set(groups.values())):
        members = [prompt_id for prompt_id in prompts if groups[prompt_id] == group_id]
        assert len({location[prompt_id] for prompt_id in members}) == 1


def test_grouped_split_rejects_mixed_strata_within_scenario():
    from topodeception.splits import build_grouped_split

    prompts = ["p0", "p1"]
    groups = {"p0": "scenario", "p1": "scenario"}
    strata = {"p0": "a", "p1": "b"}
    with pytest.raises(ValueError, match="conflicting strata"):
        build_grouped_split(prompts, groups, strata)
