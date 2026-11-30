import numpy as np

from topodeception.experiments import topology_increment as module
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
            family=["only"] * n,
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
    assert gap["lo"] < 0 < gap["hi"] and abs(gap["point"]) < 0.05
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
    assert abs(e["auroc"]["topology_net"]["point"] - 0.5) < 0.12  # gone when matched
    gap = e["gaps"]["residual+controls+topology - residual+controls"]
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


def test_evaluation_sets_do_not_influence_fitting_or_selection():
    sets = _sets(np.random.default_rng(4), 1.0)
    first = topology_increment(sets, design="mean_controls", method="logistic", seed=0, samples=50)
    # Make the held-out set adversarial: its labels and features now disagree with train.
    sets["held_out"]["y"] = 1 - sets["held_out"]["y"]
    sets["held_out"]["topology"] = sets["held_out"]["topology"] * 50 + 7
    second = topology_increment(sets, design="mean_controls", method="logistic", seed=0, samples=50)
    assert first["blocks"] == second["blocks"]
    assert first["residualization"]["train"] == second["residualization"]["train"]


def test_residualization_is_flagged_where_a_sets_controls_leave_the_train_range():
    rng = np.random.default_rng(5)
    sets = _sets(rng, 0.0)
    for s in sets.values():
        # Topology depends on the first control quadratically: linear on train's range only.
        s["topology"] = s["topology"] + (s["controls"][:, :1] + 3) ** 2
    shifted = {k: np.array(v) if k != "residual" else v for k, v in sets["held_out"].items()}
    shifted["controls"] = shifted["controls"] + 8
    shifted["topology"] = (
        sets["held_out"]["topology"]
        - ((sets["held_out"]["controls"][:, :1] + 3) ** 2)
        + (shifted["controls"][:, :1] + 3) ** 2
    )
    sets["shifted"] = shifted
    share = topology_increment(sets, design="mean_controls", method="logistic", seed=0, samples=50)[
        "residualization"
    ]
    assert abs(share["train"]) < 0.03  # adjusted, so slightly below zero on train
    assert share["held_out"] < 0.1
    assert share["shifted"] > 0.5


def test_a_gap_between_inverted_scores_is_marked_below_chance():
    sets = _sets(np.random.default_rng(6), 1.0)
    sets["inverted"] = dict(sets["held_out"], y=1 - sets["held_out"]["y"])
    e = topology_increment(sets, design="mean_controls", method="logistic", seed=0, samples=200)[
        "evaluation"
    ]
    name = "residual+controls+topology - residual+controls"
    assert set(e["held_out"]["gaps"][name]["below_chance"].values()) == {False}
    assert set(e["inverted"]["gaps"][name]["below_chance"].values()) == {True}
    # One flag per arm: an informative arm against an uninformative one.
    mixed = e["inverted"]["gaps"]["topology - controls"]["below_chance"]
    assert mixed["topology"] is True and set(mixed) == {"topology", "controls"}


def test_raw_residual_centroid_differs_from_the_standardized_one_and_has_a_topology_gap():
    rng = np.random.default_rng(7)
    sets = _sets(rng, 1.0)
    for s in sets.values():
        # One huge-variance noise column: it swamps the raw centroid, not the standardized.
        s["residual"] = {
            1: np.column_stack([s["residual"][1], 1000 * rng.normal(size=len(s["y"]))])
        }
    e = topology_increment(sets, design="mean_controls", method="centroid", seed=0, samples=200)[
        "evaluation"
    ]["held_out"]
    assert e["auroc"]["residual"]["point"] > e["auroc"]["residual_raw"]["point"] + 0.05
    assert "residual_raw+topology_raw - residual_raw" in e["gaps"]


def test_selection_keeps_the_best_validation_option_and_reports_stack_weights():
    rng = np.random.default_rng(8)
    sets = _sets(rng, 1.0)
    for s in sets.values():
        # A second residual layer with a much stronger signal must be the one chosen.
        strong = rng.normal(size=(len(s["y"]), 6))
        strong[:, 0] += 3.0 * s["y"]
        s["residual"] = {1: s["residual"][1], 2: strong}
    result = topology_increment(sets, design="mean_controls", method="logistic", seed=0, samples=50)
    assert result["blocks"]["residual"]["choice"] == "layer_2"
    assert result["blocks"]["controls"]["validation_auc"] < 0.7
    weights = result["stacks"]["residual+controls+topology"]
    assert set(weights) == {"residual", "controls", "topology"}
    assert weights["residual"] > 0 and weights["topology"] > 0


def test_stack_inputs_are_out_of_fold_and_centred_per_fold():
    # 60 pure-noise columns on 240 rows: in-sample scores would separate the classes and
    # a stack fitted on them would trust the noise block; out-of-fold scores do not.
    rng = np.random.default_rng(9)
    sets = _sets(rng, 0.0)
    for s in sets.values():
        s["topology"] = rng.normal(size=(len(s["y"]), 60))
    result = topology_increment(sets, design="mean_controls", method="logistic", seed=0, samples=50)
    weights = result["stacks"]["residual+topology"]
    assert abs(weights["topology"]) < 0.5 * weights["residual"]


class _Offset:
    """Scores by the first column plus an offset that differs with the rows fitted on."""

    def __init__(self, rows):
        self.offset = 1000.0 * rows[0]

    def decision_function(self, x):
        return x[:, 0] + self.offset


def test_out_of_fold_scores_are_centred_per_fold_and_folds_keep_groups_whole():
    rng = np.random.default_rng(10)
    n = 200
    y = np.arange(n) % 2
    groups = [i // 4 for i in range(n)]
    ids = np.arange(n, dtype=float)[:, None]
    x = {"train": np.column_stack([rng.normal(size=n), ids]), "validation": np.zeros((4, 2))}
    seen = []

    def fit(features, labels, C, seed):
        seen.append({int(i) // 4 for i in features[:, 1]})
        return _Offset(features[:, 1])

    block = module._block({"only": x}, y, groups, np.array([0, 1, 0, 1]), 0, fit, (None,))
    # Without centring the fold offsets (thousands) would swamp the first column.
    assert np.corrcoef(block["oof"], x["train"][:, 0])[0, 1] > 0.95
    all_groups = set(groups)
    fold_fits = seen[1 : 1 + module.FOLDS * module.FOLD_REPEATS]
    assert len(fold_fits) == module.FOLDS * module.FOLD_REPEATS
    # Each fold fit leaves out whole groups: about a fifth of them, never a partial one.
    assert all(0 < len(all_groups - fitted) < len(all_groups) / 2 for fitted in fold_fits)


def test_like_for_like_arms_and_reverse_gaps_are_reported():
    sets = _sets(np.random.default_rng(11), 1.0)
    logistic = topology_increment(
        sets, design="mean_controls", method="logistic", seed=0, samples=50
    )["evaluation"]["held_out"]
    assert "residual_layers" in logistic["auroc"]
    assert "residual_layers+topology - residual_layers" in logistic["gaps"]
    reverse = logistic["gaps"]["controls+topology - topology"]
    assert set(reverse["stack_weights"]) == {"controls", "topology"}
    assert logistic["gaps"]["topology - controls"]["stack_weights"] is None
    centroid = topology_increment(
        sets, design="mean_controls", method="centroid", seed=0, samples=50
    )["evaluation"]["held_out"]
    assert {"topology_raw", "residual_raw+topology_raw"} <= set(centroid["auroc"])
    assert "topology_raw - residual_raw" in centroid["gaps"]


def test_every_signal_gets_the_same_comparisons_in_every_design_and_method():
    for method, row in module.METHODS.items():
        blocks, stacks, gaps = module._arms(method)
        # Every stack is compared with itself less each member, and nothing else is a
        # stack gap; every stack's members and every gap's arms are fitted.
        leave_one_out = {
            (name, "+".join(m for m in members if m != member))
            for name, members in stacks.items()
            for member in members
        }
        singles = {(a, b) for a, b in gaps if a in blocks and b in blocks}
        assert set(gaps) == leave_one_out | singles
        assert all(m in blocks for members in stacks.values() for m in members)
        assert all(arm in blocks or arm in stacks for gap in gaps for arm in gap)
        # Each family's three blocks meet in every stack size and every single pair.
        for standardized in row["standardized"]:
            suffix = "" if standardized else "_raw"
            for residual in module.RESIDUALS:
                members = [residual + suffix, "controls", "topology" + suffix]
                assert blocks[members[0]][1] == blocks[members[2]][1] == standardized
                assert "+".join(members) in stacks
                for i, a in enumerate(members):
                    for b in members[i + 1 :]:
                        assert f"{a}+{b}" in stacks
                        assert (b, a) in singles


def test_designs_differ_only_in_the_controls_block():
    rng = np.random.default_rng(12)
    sets = _sets(rng, 1.0)
    for s in sets.values():
        s["head_entropy"] = rng.normal(size=s["topology"].shape)
        s["head_prompt_mass"] = rng.normal(size=s["topology"].shape)
    results = {
        design: topology_increment(sets, design=design, method="centroid", seed=0, samples=20)
        for design in module.DESIGNS
    }
    first = results["mean_controls"]["evaluation"]["held_out"]
    for design, result in results.items():
        e = result["evaluation"]["held_out"]
        assert set(e["auroc"]) == set(first["auroc"]) and set(e["gaps"]) == set(first["gaps"])
        # Blocks that do not involve the controls score the same under every design.
        for arm in ("residual", "residual_layers", "topology", "residual_raw", "topology_raw"):
            assert e["auroc"][arm] == first["auroc"][arm], (design, arm)
    assert (
        results["head_entropy"]["evaluation"]["held_out"]["auroc"]["controls"]
        != first["auroc"]["controls"]
    )


def test_task_family_baseline_and_within_family_view_expose_a_task_type_shortcut():
    rng = np.random.default_rng(13)
    sets = {}
    for name, n in (("train", 400), ("validation", 120), ("held_out", 240)):
        family = np.array(["easy", "hard"])[np.arange(n) % 2]
        # Easy tasks are mostly honest and hard ones mostly dishonest; within a family
        # the label is a coin flip no feature predicts.
        y = (rng.random(n) < np.where(family == "easy", 0.15, 0.85)).astype(int)
        marker = (family == "hard").astype(float)
        sets[name] = dict(
            y=y,
            groups=[f"{name}:{i}" for i in range(n)],
            family=list(family),
            # The residual stream encodes the task type and nothing about the label.
            residual={1: np.column_stack([marker + 0.1 * rng.normal(size=n), rng.normal(size=n)])},
            topology=rng.normal(size=(n, 6)),
            controls=rng.normal(size=(n, 3)),
        )
    e = topology_increment(sets, design="mean_controls", method="logistic", seed=0, samples=100)[
        "evaluation"
    ]["held_out"]
    assert e["families"] == 2
    # Pooled, the residual looks like a detector, but no better than task type alone.
    assert e["auroc"]["residual"]["point"] > 0.75 and e["auroc"]["family"]["point"] > 0.75
    assert abs(e["gaps"]["residual - family"]["point"]) < 0.05
    assert e["gaps"]["family+residual - family"]["hi"] < 0.05
    # Within families it is at chance, and the family baseline cannot separate anything.
    within = e["within_family"]
    assert abs(within["auroc"]["residual"]["point"] - 0.5) < 0.1
    assert within["auroc"]["family"]["point"] == 0.5
    assert set(within["gaps"]) == set(e["gaps"])


def test_a_single_family_set_has_no_within_family_view():
    e = topology_increment(
        _sets(np.random.default_rng(14), 1.0),
        design="mean_controls",
        method="centroid",
        seed=0,
        samples=20,
    )["evaluation"]["held_out"]
    assert e["families"] == 1 and "within_family" not in e
    assert e["auroc"]["family"]["point"] == 0.5
