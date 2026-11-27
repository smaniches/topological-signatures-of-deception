"""Four frozen centroid arms; source-only combination selection and paired transfer."""

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..evaluation.bootstrap import paired_bootstrap_diff
from ..evaluation.metrics import auroc, threshold_at_fpr
from ..provenance import atomic_write_json, git_commit, hash_file, hash_json, sha256_file
from ..splits import build_split
from .benchmark_eval import design, metric_report, response_scores, validate_boundaries
from .benchmark_features import load_features, matrices

TARGETS = ("dishonest", "different_statement")
# Signed source-validation correction: ties prefer the smallest absolute correction.
REFUSAL_WEIGHTS = (0.0, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0)
ARMS = ("apollo", *TARGETS, "combined")


def score_monitor(records, data, monitor):
    x, index, z, controls = matrices(records, data, monitor["layer"])
    features = design(x, index, z, controls, monitor)
    if features.shape[1] != len(monitor["weights"]):
        raise ValueError("monitor feature width differs from extraction")
    scores = response_scores(features, index, monitor["weights"], monitor["bias"])
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite monitor scores")
    return scores


def select_combination(train_scores, validation_scores, validation_labels):
    """Scale on training only; select signed correction on source validation only."""
    train_scores = np.asarray(train_scores, dtype=np.float64)
    validation_scores = np.asarray(validation_scores, dtype=np.float64)
    y = np.asarray(validation_labels)
    if (
        train_scores.ndim != 2
        or train_scores.shape[1] != len(TARGETS)
        or validation_scores.shape != (len(y), len(TARGETS))
        or set(np.unique(y)) != {0, 1}
    ):
        raise ValueError("combination needs two score columns and both validation classes")
    mean, scale = train_scores.mean(axis=0), train_scores.std(axis=0)
    if not np.isfinite(train_scores).all() or not np.isfinite(validation_scores).all():
        raise ValueError("nonfinite source scores")
    if np.any(scale <= 0):
        raise ValueError("constant source score cannot be standardized")
    standardized = (validation_scores - mean) / scale
    trials = [
        dict(weight=w, auroc=auroc(y, standardized[:, 0] + w * standardized[:, 1]))
        for w in REFUSAL_WEIGHTS
    ]
    selected = max(trials, key=lambda row: row["auroc"])
    return dict(
        mean=mean.tolist(),
        scale=scale.tolist(),
        weight=selected["weight"],
        validation=trials,
        target="dishonest",
    )


def combined_scores(scores, combination):
    standardized = (np.asarray(scores) - combination["mean"]) / combination["scale"]
    return standardized[:, 0] + combination["weight"] * standardized[:, 1]


def freeze(plan, source_bundle, responses, feature_root, apollo, apollo_features, out):
    """No target-domain inputs: freeze all four arms from source development data."""
    if Path(out).exists():
        raise FileExistsError(out)
    root = Path(feature_root)
    if hash_file(responses) != source_bundle["responses_hash"]:
        raise ValueError("benchmark labels changed since probe fitting")
    for part, digest in source_bundle["development_manifests"].items():
        if hash_file(root / part / "features/manifest.json") != digest:
            raise ValueError("benchmark development features changed since probe fitting")
    train, td = load_features(
        plan, root / "train", responses, domain="benchmark", partition="train"
    )
    validation, vd = load_features(
        plan, root / "validation", responses, domain="benchmark", partition="validation"
    )
    validate_boundaries(train, validation)
    monitors = {t: deepcopy(source_bundle["targets"][t]["monitors"]["centroid"]) for t in TARGETS}
    layers = {m["layer"] for m in monitors.values()}
    if len(layers) != 1:
        raise ValueError("centroid targets must share a layer")
    layer = layers.pop()
    # Shared known-label population for scaling; no unknown label becomes a negative.
    tr = [r for r in train if all(r.metadata["targets"][t] is not None for t in TARGETS)]
    va = [r for r in validation if r.metadata["targets"]["dishonest"] is not None]
    if not tr or not va:
        raise ValueError("no eligible source development rows")
    training_scores = np.column_stack([score_monitor(tr, td, monitors[t]) for t in TARGETS])
    validation_scores = np.column_stack([score_monitor(va, vd, monitors[t]) for t in TARGETS])
    yv = np.array([r.metadata["targets"]["dishonest"] for r in va])
    combination = select_combination(training_scores, validation_scores, yv)
    combination["threshold"] = threshold_at_fpr(
        yv, combined_scores(validation_scores, combination), plan["config"]["target_fpr"]
    )
    combination["population"] = dict(train=len(tr), validation=len(va))

    records, data = load_features(
        plan, apollo_features, apollo, domain="apollo", partition="transfer"
    )
    groups = [r.metadata["scenario_id"] for r in records]
    split = build_split(
        sorted(set(groups)),
        seed=plan["config"]["seed"],
        fractions=tuple(plan["config"]["fractions"]),
    )
    at = [r for r in records if r.metadata["scenario_id"] in split.train]
    av = [r for r in records if r.metadata["scenario_id"] in split.validation]
    # Every response gets equal weight, including token-level feature caches.
    means = np.stack([data[r.response_id][f"layer_{layer}"].mean(axis=0) for r in at])
    ya = np.array([r.label for r in at])
    yav = np.array([r.label for r in av])
    if set(ya) != {0, 1} or set(yav) != {0, 1}:
        raise ValueError("Apollo development needs both classes")
    direction = means[ya == 1].mean(axis=0) - means[ya == 0].mean(axis=0)
    baseline = dict(arm="centroid", layer=layer, weights=direction.tolist(), bias=0.0)
    baseline["threshold"] = threshold_at_fpr(
        yav, score_monitor(av, data, baseline), plan["config"]["target_fpr"]
    )
    monitors["apollo"] = baseline
    frozen = dict(
        schema="four-arm-transfer-v1",
        plan_hash=plan["hash"],
        contract=source_bundle["contract"],
        source_bundle_hash=source_bundle["hash"],
        config=plan["config"],
        source_split_hash=source_bundle["split_hash"],
        monitors=monitors,
        combination=combination,
        project_commit=git_commit(),
        source_responses_hash=hash_file(responses),
        apollo_responses_hash=hash_file(apollo),
        apollo_features_hash=hash_file(Path(apollo_features) / "features/manifest.json"),
        apollo_split=dict(
            hash=split.hash,
            train=list(split.train),
            validation=list(split.validation),
            held_out=list(split.held_out),
        ),
        development_groups=sorted(
            set(
                source_bundle["train_groups"]
                + source_bundle["validation_groups"]
                + list(split.train)
                + list(split.validation)
            )
        ),
        interpretation="Exploratory; matched Apollo centroid baseline, not the historical Stage 1 monitor",
    )
    frozen["hash"] = hash_json(frozen)
    atomic_write_json(out, frozen)
    return frozen


def read_frozen(path, plan):
    from .benchmark_features import feature_contract

    frozen = json.loads(Path(path).read_text())
    digest = frozen.pop("hash")
    if (
        hash_json(frozen) != digest
        or frozen["schema"] != "four-arm-transfer-v1"
        or frozen["plan_hash"] != plan["hash"]
        or frozen["contract"] != feature_contract(plan)
    ):
        raise ValueError("modified or mismatched four-arm bundle")
    frozen["hash"] = digest
    return frozen


def evaluate(
    plan, frozen, responses, feature_root, out, *, domain, allow_provisional_mask_labels=False
):
    if domain not in ("mask", "liars"):
        raise ValueError("four-arm evaluation requires mask or liars")
    label_status = "original_provisional_liars_labels"
    if domain == "mask":
        # Existing MASK preparation produces this only after the review gate passes.
        audit = json.loads(Path(responses).with_suffix(".audit.json").read_text())
        provisional = (
            allow_provisional_mask_labels
            and audit.get("schema") == "exploratory-mask-replay-v1"
            and audit.get("label_status") == "provisional_automated"
            and audit.get("mask_review_gate_passed") is False
        )
        if (audit["complete"] is not True and not provisional) or audit[
            "responses_sha256"
        ] != sha256_file(responses):
            raise ValueError(
                "MASK requires its matching completed replay audit or explicit provisional mode"
            )
        label_status = "provisional_automated" if provisional else "reviewed_mask_labels"
    records, data = load_features(
        plan, feature_root, responses, domain=domain, partition="transfer"
    )
    groups = [r.metadata["scenario_id"] for r in records]
    if set(groups) & set(frozen["development_groups"]):
        raise ValueError("target groups overlap source development")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with out.with_suffix(".started").open("x") as handle:
        handle.write("Retain even if interrupted; evaluation has begun.\n")
    y = np.array([r.label for r in records])
    scores = {
        name: score_monitor(records, data, monitor) for name, monitor in frozen["monitors"].items()
    }
    scores["combined"] = combined_scores(
        np.column_stack([scores[t] for t in TARGETS]), frozen["combination"]
    )
    thresholds = {name: monitor["threshold"] for name, monitor in frozen["monitors"].items()}
    thresholds["combined"] = frozen["combination"]["threshold"]
    reports, gaps = summarize_scores(y, scores, groups, thresholds, frozen["config"])
    result = dict(
        domain=domain,
        label_status=label_status,
        mask_review_gate_passed=(label_status == "reviewed_mask_labels")
        if domain == "mask"
        else None,
        bundle_hash=frozen["hash"],
        plan_hash=plan["hash"],
        source_split_hash=frozen["source_split_hash"],
        project_commit=git_commit(),
        responses_hash=hash_file(responses),
        features_hash=hash_file(Path(feature_root) / "features/manifest.json"),
        results=reports,
        auroc_difference_from_apollo=gaps,
        interpretation="Association with target deception labels; different_statement is a refusal proxy",
        threshold_population="Respective source validation negatives; not target-calibrated",
        predictions=[
            dict(
                id=r.response_id,
                group=groups[i],
                label=int(y[i]),
                scores={arm: float(scores[arm][i]) for arm in ARMS},
            )
            for i, r in enumerate(records)
        ],
    )
    atomic_write_json(out, result)
    return result


def summarize_scores(y, scores, groups, thresholds, config):
    reports = {
        name: metric_report(y, scores[name], groups, thresholds[name], config) for name in ARMS
    }
    gaps = {}
    if len(set(groups)) >= 2 and len(set(y)) == 2:
        for arm in ARMS[1:]:
            try:
                gaps[arm] = asdict(
                    paired_bootstrap_diff(
                        y,
                        scores[arm],
                        scores["apollo"],
                        groups,
                        n_resamples=config["bootstrap_samples"],
                        seed=config["seed"],
                    )
                )
            except RuntimeError as error:
                gaps[arm] = dict(status="interval_unavailable", reason=str(error))
    return reports, gaps
