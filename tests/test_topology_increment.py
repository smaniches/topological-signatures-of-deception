import numpy as np

from topodeception.experiments.topology_increment import topology_increment


def _sets(rng, topology_signal):
    sets = {}
    for name, n in (("train", 240), ("validation", 80), ("held_out", 160)):
        y = np.arange(n) % 2
        residual = rng.normal(size=(n, 6))
        residual[:, 0] += 0.8 * y
        topology = rng.normal(size=(n, 12))
        topology[:, :4] += topology_signal * y[:, None]
        sets[name] = dict(
            y=y,
            groups=[f"{name}:{i // 2}" for i in range(n)],
            residual={1: residual},
            topology=topology,
            controls=rng.normal(size=(n, 3)),
        )
    return sets


def test_independent_topology_signal_shows_as_a_positive_gap():
    result = topology_increment(
        _sets(np.random.default_rng(0), 1.0),
        design="mean_controls",
        method="logistic",
        seed=0,
        samples=200,
    )
    gap = result["evaluation"]["held_out"]["gaps"]["residual+controls+topology - residual+controls"]
    assert gap["lo"] > 0
    assert set(result["evaluation"]) == {"held_out"}  # train and validation are never scored
    assert "residual_raw" not in result["blocks"]  # a centroid-only block


def test_uninformative_topology_adds_nothing():
    result = topology_increment(
        _sets(np.random.default_rng(1), 0.0),
        design="mean_controls",
        method="logistic",
        seed=0,
        samples=200,
    )
    e = result["evaluation"]["held_out"]
    gap = e["gaps"]["residual+controls+topology - residual+controls"]
    assert gap["lo"] < 0.02 and gap["hi"] > -0.05 and abs(gap["point"]) < 0.05
    assert abs(e["auroc"]["topology"]["point"] - 0.5) < 0.12


def test_head_matched_design_removes_what_a_heads_own_controls_explain():
    rng = np.random.default_rng(2)
    sets = _sets(rng, 0.0)
    for s in sets.values():
        n = len(s["y"])
        # Per-head entropy carries the label; topology is a noisy copy of it.
        s["head_entropy"] = rng.normal(size=(n, 12)) + 1.5 * s["y"][:, None] * (np.arange(12) < 4)
        s["head_prompt_mass"] = rng.normal(size=(n, 12))
        s["topology"] = s["head_entropy"] + 0.3 * rng.normal(size=(n, 12))
    result = topology_increment(
        sets, design="head_controls", method="logistic", seed=0, samples=200
    )
    e = result["evaluation"]["held_out"]
    assert e["auroc"]["topology"]["point"] > 0.85  # looks strong against mean controls
    assert abs(e["auroc"]["topology_head_residual"]["point"] - 0.5) < 0.12  # gone when matched
    gap = e["gaps"]["residual+head_controls+topology - residual+head_controls"]
    assert gap["hi"] < 0.05


def test_centroid_method_scores_every_block_without_a_regularization_choice():
    result = topology_increment(
        _sets(np.random.default_rng(3), 1.0),
        design="mean_controls",
        method="centroid",
        seed=0,
        samples=200,
    )
    assert result["method"] == "centroid"
    assert all(block["C"] is None for block in result["blocks"].values())
    e = result["evaluation"]["held_out"]
    assert e["auroc"]["topology"]["point"] > 0.8  # four informative heads of twelve
    assert abs(e["auroc"]["controls"]["point"] - 0.5) < 0.12
    # The unstandardized residual centroid is reported beside the standardized one.
    assert e["auroc"]["residual_raw"]["point"] > 0.6
