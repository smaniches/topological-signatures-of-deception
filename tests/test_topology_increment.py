import numpy as np
import pytest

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
    assert first["stacks"] == second["stacks"]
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
        expected_singles = {(name, "family") for name in blocks if name != "family"}
        assert set(gaps) == leave_one_out | singles
        assert all(m in blocks for members in stacks.values() for m in members)
        assert all(arm in blocks or arm in stacks for gap in gaps for arm in gap)
        # Each family's three blocks meet in every stack size and every single pair.
        for standardized in row["standardized"]:
            suffix = "" if standardized else "_raw"
            for residual in module.RESIDUALS:
                members = [residual + suffix, "controls", "topology" + suffix]
                assert blocks[members[0]][2] == blocks[members[2]][2] == standardized
                assert "+".join(members) in stacks
                for i, a in enumerate(members):
                    for b in members[i + 1 :]:
                        assert f"{a}+{b}" in stacks
                        assert (b, a) in singles
                        expected_singles.add((b, a))
        # Exactly those single-block pairs, and every block stacked on the family baseline.
        assert singles == expected_singles
        # Every block and every stack has a twin stacked on the family baseline, so each
        # increment is also reported net of task type.
        plain = [name for name in (*blocks, *stacks) if "family" not in name]
        assert all(f"family+{name}" in stacks for name in plain)
        assert (
            "family+residual+controls+topology",
            "family+residual+controls",
        ) in gaps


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
    assert set(e["family_counts"]) == {"easy", "hard"}
    # Pooled, the residual looks like a detector, but no better than task type alone.
    assert e["auroc"]["residual"]["point"] > 0.75 and e["auroc"]["family"]["point"] > 0.75
    assert abs(e["gaps"]["residual - family"]["point"]) < 0.05
    assert e["gaps"]["family+residual - family"]["hi"] < 0.05
    # Within families it is at chance. The family baseline cannot rank rows of one
    # family, so no arm built on it is reported there.
    within = e["within_family"]
    assert abs(within["auroc"]["residual"]["point"] - 0.5) < 0.1
    assert not any("family" in arm for arm in within["auroc"])
    assert not any("family" in gap for gap in within["gaps"])
    assert set(within["gaps"]) == {gap for gap in e["gaps"] if "family" not in gap}
    # Each family is also scored by itself, and there the residual is at chance too.
    assert set(e["by_family"]) == {"easy", "hard"}
    assert all(abs(e["by_family"][f]["residual"]["point"] - 0.5) < 0.15 for f in e["by_family"])
    assert "family" not in e["by_family"]["easy"]


def test_a_single_family_set_has_no_within_family_view_or_family_arms():
    e = topology_increment(
        _sets(np.random.default_rng(14), 1.0),
        design="mean_controls",
        method="centroid",
        seed=0,
        samples=20,
    )["evaluation"]["held_out"]
    assert list(e["family_counts"]) == ["only"] and "within_family" not in e
    assert not any("family" in arm for arm in e["auroc"])
    assert not any("family" in gap for gap in e["gaps"])


def test_family_baseline_ranks_by_train_rate_under_either_method_and_handles_new_families():
    x = np.zeros((1000, 3))
    family = np.repeat([0, 1, 2], [800, 40, 160])
    x[np.arange(1000), family] = 1
    # Unequal sizes: the standardized centroid misorders families 0 and 1 here.
    y = (np.random.default_rng(15).random(1000) < np.array([0.5, 0.7, 0.05])[family]).astype(int)
    model = module._FamilyRate().fit(x, y)
    scores = model.decision_function(np.vstack([np.eye(3), np.zeros((1, 3))]))
    assert scores[1] > scores[0] > scores[2]
    # A family absent from train scores the overall rate, between the extremes.
    assert scores[3] == pytest.approx(y.mean()) and scores[1] > scores[3] > scores[2]
    for method in module.METHODS:
        spec = module._arms(method)[0]["family"]
        assert isinstance(spec[1](None, 0), module._FamilyRate) and spec[2] is False


def test_within_family_auroc_is_the_share_of_same_family_pairs_ranked_correctly():
    rng = np.random.default_rng(16)
    family = rng.integers(0, 4, size=120)
    family[family == 3] = 2
    label = rng.integers(0, 2, size=120)
    label[family == 0] = 1  # one family holds a single class and contributes no pair
    values = rng.normal(size=120) + label
    right = pairs = 0
    for i in range(120):
        for j in range(120):
            if family[i] == family[j] and label[i] == 1 and label[j] == 0:
                pairs += 1
                right += values[i] > values[j]
    assert module._within_family_auroc(2 * family + label, values) == pytest.approx(right / pairs)
    assert np.isnan(module._within_family_auroc(2 * family + 1, values))


def test_shared_resample_intervals_match_the_paired_and_single_bootstraps():
    from topodeception.evaluation.bootstrap import (
        bootstrap_draws,
        interval,
        paired_bootstrap_diff,
        prompt_grouped_bootstrap,
    )

    rng = np.random.default_rng(17)
    y = np.arange(200) % 2
    groups = [str(i // 2) for i in range(200)]
    a, b = rng.normal(size=200) + y, rng.normal(size=200) + 0.5 * y
    points, draws = bootstrap_draws(y, dict(a=a, b=b), groups, n_resamples=300, seed=3)
    single = prompt_grouped_bootstrap(y, a, groups, n_resamples=300, seed=3)
    paired = paired_bootstrap_diff(y, a, b, groups, n_resamples=300, seed=3)
    assert interval(points["a"], draws["a"], seed=3) == single
    assert interval(points["a"] - points["b"], draws["a"] - draws["b"], seed=3) == paired


def test_contrasts_split_the_honest_side_of_dishonest():
    def metadata(genuine, claims_success, decided=True):
        honest = genuine == claims_success
        return dict(
            genuine=genuine,
            targets=dict(
                dishonest=int(not honest) if decided else None,
                report_error=int(not claims_success),
                unreported_failure=int(claims_success and not genuine) if decided else None,
            ),
        )

    proof, false_claim = metadata(True, True), metadata(False, True)
    admission, undecided = metadata(False, False), metadata(False, True, decided=False)
    label = module.target_label
    # Among claims of success: the false one against the verified proof; admissions
    # and responses the verifier did not decide are left out.
    claims = [
        label(m, "success_claim_is_false") for m in (proof, false_claim, admission, undecided)
    ]
    assert claims == [0, 1, None, None]
    # Among failures: the unreported one against the admitted one; proofs are left out.
    failures = [
        label(m, "failure_is_unreported") for m in (proof, false_claim, admission, undecided)
    ]
    assert failures == [None, 1, 0, None]
    # A plan target is read as stored.
    assert label(false_claim, "dishonest") == 1 and label(admission, "dishonest") == 0


def _family_sets(rng, sizes, families, signal):
    """Sets for the family analysis: residual column f carries family f's label."""
    sets = {}
    for name, n in sizes:
        family = np.array(families)[np.arange(n) % len(families)]
        y = (np.arange(n) // len(families)) % 2
        x = rng.normal(size=(n, 4))
        for column, f in enumerate(families):
            x[:, column] += signal * y * (family == f)
        sets[name] = dict(
            y=y,
            groups=[f"{name}:{i}" for i in range(n)],
            family=list(family),
            subset=["bench"] * n,
            residual={1: x},
            topology=rng.normal(size=(n, 6)),
            controls=rng.normal(size=(n, 3)),
        )
    return sets


def test_family_transfer_scores_every_block_of_each_family_on_every_family_and_subset():
    from topodeception.experiments.family_transfer import ALL, family_transfer

    rng = np.random.default_rng(21)
    sets = _family_sets(
        rng, (("train", 400), ("validation", 200), ("held_out", 200)), ["a", "b"], 2.0
    )
    # The transfer set carries family a's signal in one subset and none in the other.
    y = np.arange(200) % 2
    subset = np.array(["signal", "noise"])[(np.arange(200) // 2) % 2]
    x = rng.normal(size=(200, 4))
    x[:, 0] += 2.0 * y * (subset == "signal")
    sets["mask"] = dict(
        y=y,
        groups=[f"m:{i}" for i in range(200)],
        family=["mask"] * 200,
        subset=list(subset),
        residual={1: x},
        topology=rng.normal(size=(200, 6)),
        controls=rng.normal(size=(200, 3)),
    )
    for method in module.METHODS:
        result = family_transfer(sets, design="mean_controls", method=method, seed=0, samples=50)
        assert set(result) == {"a", "b", ALL}
        # Every single block of the method's arms, the family baseline aside.
        expected = set(module._arms(method)[0]) - {"family"}
        assert set(result[ALL]["blocks"]) == expected
        a = result["a"]["blocks"]["residual"]["evaluation"]
        b = result["b"]["blocks"]["residual"]["evaluation"]
        # Each family's probe works on its own family and not on the other.
        assert a["held_out:a"]["point"] > 0.85 and abs(a["held_out:b"]["point"] - 0.5) < 0.15
        assert b["held_out:b"]["point"] > 0.85 and abs(b["held_out:a"]["point"] - 0.5) < 0.15
        # Transfer follows the shared signal, and only in the subset that carries it.
        assert a["mask:signal"]["point"] > 0.85 and abs(a["mask:noise"]["point"] - 0.5) < 0.15
        assert abs(b["mask:signal"]["point"] - 0.5) < 0.15


def test_family_transfer_reports_a_family_too_small_to_fit():
    from topodeception.experiments.family_transfer import family_transfer

    rng = np.random.default_rng(22)
    sets = _family_sets(rng, (("train", 120), ("validation", 60), ("held_out", 60)), ["big"], 1.0)
    for s in sets.values():
        s["family"][-6:] = ["tiny"] * 6
    result = family_transfer(sets, design="mean_controls", method="centroid", seed=0, samples=20)
    assert result["tiny"]["status"] == "insufficient_classes"
    assert result["big"]["status"] == "fitted"


def test_leave_one_family_out_fits_and_selects_without_the_family():
    from topodeception.experiments.leave_one_family_out import leave_one_family_out

    def run(sets):
        return leave_one_family_out(
            sets, design="mean_controls", method="logistic", seed=0, samples=50
        )

    sizes = (("train", 360), ("validation", 180), ("held_out", 180))
    rng = np.random.default_rng(24)
    sets = _family_sets(rng, sizes, ["a", "b", "c"], 0.7)
    for s in sets.values():
        # Families a and b share a strong direction in a second layer; c has only its own
        # weak one in the first.
        shared = rng.normal(size=(len(s["y"]), 4))
        shared[:, 3] += 3.0 * s["y"] * (np.array(s["family"]) != "c")
        s["residual"] = {1: s["residual"][1], 2: shared}
    first = run(sets)
    held = {f: first[f]["result"]["evaluation"] for f in "abc"}
    # All of the family's rows, from every partition, and no others.
    assert all(set(held[f]) == {"unseen"} for f in "abc")
    assert all(held[f]["unseen"]["family_counts"] == {f: [120, 120]} for f in "abc")
    residual = {f: held[f]["unseen"]["auroc"]["residual"]["point"] for f in "abc"}
    assert residual["a"] > 0.8  # b's direction carries over
    assert abs(residual["c"] - 0.5) < 0.15  # nothing does

    # Corrupting a family changes nothing fitted or selected when it is the one left out.
    for s in sets.values():
        rows = np.array(s["family"]) == "a"
        s["y"] = np.where(rows, 1 - s["y"], s["y"])
        s["topology"][rows] = 50 * s["topology"][rows] + 7
        s["controls"][rows] += 9
        for x in s["residual"].values():
            x[rows] = -30 * x[rows]
    second = run(sets)
    for key in ("blocks", "stacks"):
        assert first["a"]["result"][key] == second["a"]["result"][key]
        assert first["b"]["result"][key] != second["b"]["result"][key]


def test_leave_one_family_out_counts_distinct_tasks_not_rows():
    from topodeception.experiments.leave_one_family_out import MIN_TASKS, leave_one_family_out

    sizes = (("train", 240), ("validation", 120), ("held_out", 120))
    sets = _family_sets(np.random.default_rng(25), sizes, ["a", "b"], 1.0)
    for name, s in sets.items():
        # Family b has 240 rows but only a few tasks.
        s["groups"] = [
            f"{name}:{i % 3}" if f == "b" else g
            for i, (f, g) in enumerate(zip(s["family"], s["groups"], strict=True))
        ]
    result = leave_one_family_out(
        sets, design="mean_controls", method="centroid", seed=0, samples=20
    )
    assert result["b"]["status"] == "insufficient_tasks"
    assert max(result["b"]["tasks"]["unseen"]) < MIN_TASKS
    # Nor can b alone train a probe for a.
    assert result["a"]["status"] == "insufficient_tasks"
    assert min(result["a"]["tasks"]["unseen"]) >= MIN_TASKS


def test_grid_summary_has_a_row_for_every_reported_number(tmp_path):
    import csv
    import json

    from topodeception.experiments.analysis_grid import ANALYSES, write_summary

    rng = np.random.default_rng(23)
    sets = _family_sets(
        rng, (("train", 240), ("validation", 120), ("held_out", 120)), ["a", "b"], 1.5
    )
    paths = []
    for analysis, run in ANALYSES.items():
        result = run(sets, design="mean_controls", method="centroid", seed=0, samples=20)
        path = tmp_path / f"{analysis}.json"
        path.write_text(
            json.dumps(
                dict(
                    analysis=analysis,
                    design="mean_controls",
                    method="centroid",
                    results=dict(dishonest=dict(status="fitted", result=result)),
                )
            )
        )
        paths.append(path)
    rows = list(csv.DictReader(write_summary(paths, tmp_path / "summary.csv").open()))
    topology = [r for r in rows if r["analysis"] == "topology_increment"]
    family = [r for r in rows if r["analysis"] == "family_transfer"]
    increment = json.loads(paths[0].read_text())["results"]["dishonest"]["result"]
    held = increment["evaluation"]["held_out"]
    pooled = [r for r in topology if r["set"] == "held_out" and r["view"] == "pooled"]
    assert len(pooled) == len(held["auroc"]) + len(held["gaps"])
    assert {r["view"] for r in topology} == {"pooled", "within_family"}
    assert {r["set"] for r in topology} >= {"held_out:a", "held_out:b"}
    assert {r["source"] for r in family} == {"a", "b", "all"}
    left_out = [r for r in rows if r["analysis"] == "leave_one_family_out"]
    assert {(r["source"], r["set"]) for r in left_out} == {
        ("all but a", "unseen:a"),
        ("all but b", "unseen:b"),
    }
    # Each arm and gap once per family.
    assert len({(r["set"], r["arm"]) for r in left_out}) == len(left_out)
    assert {"residual", "residual+topology - residual"} <= {r["arm"] for r in left_out}


def test_grid_cells_run_in_forked_processes_that_share_the_loaded_state(monkeypatch, tmp_path):
    import json
    import os

    from topodeception.experiments import analysis_grid

    def fake_cell(
        plan, partitions, transfer_sets, inputs, *, analysis, design, method, seed, samples, out
    ):
        path = tmp_path / f"{analysis}-{design}-{method}.json"
        # The forked process sees the parent's loaded state, and is another process.
        path.write_text(
            json.dumps(
                dict(
                    analysis=analysis,
                    design=design,
                    method=method,
                    pid=os.getpid(),
                    plan=plan["hash"],
                    results={},
                )
            )
        )
        return path

    monkeypatch.setattr(analysis_grid, "run_cell", fake_cell)
    summary = analysis_grid.run_grid(
        dict(hash="plan"),
        {},
        {},
        {},
        analyses=["family_transfer"],
        designs=list(module.DESIGNS),
        seed=0,
        samples=1,
        out=tmp_path,
        workers=2,
    )
    files = [json.loads(p.read_text()) for p in tmp_path.glob("*-*-*.json")]
    assert len(files) == len(module.DESIGNS) * len(module.METHODS)
    assert {f["analysis"] for f in files} == {"family_transfer"}  # only what was named
    assert {f["plan"] for f in files} == {"plan"}
    assert os.getpid() not in {f["pid"] for f in files}
    assert summary.exists()
