"""Train/validation selection, portable frozen linear monitors, and transfer scoring."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

from ..evaluation.bootstrap import paired_bootstrap_diff, prompt_grouped_bootstrap
from ..evaluation.metrics import auroc, threshold_at_fpr, tpr_at_fpr
from ..probe.augmented import fit_linear
from ..provenance import atomic_write_json, git_commit, hash_file, hash_json
from .benchmark_data import fresh_directory
from .benchmark_features import feature_contract, load_features, matrices

# Each arm states whether it uses residuals, which controls, which topology, and how it
# is fitted. "logistic" arms search layer, C and head count on validation. "centroid"
# arms have nothing to select: at the middle configured layer, the residual direction is
# the difference between the positive and negative training means (Apollo's MMS
# detector), and centroid_controls adds the controls model with the weakest configured
# regularization, each score standardized over the training responses, equal weights.
ARMS = {
    "linear": (True, (), False, False, "logistic"),
    "entropy_only": (False, (1,), False, False, "logistic"),
    "controls_only": (False, (0, 1, 2, 3), False, False, "logistic"),
    "topology_only": (False, (), True, False, "logistic"),
    "linear_entropy": (True, (1,), False, False, "logistic"),
    "linear_controls": (True, (0, 1, 2, 3), False, False, "logistic"),
    "linear_topology": (True, (), True, False, "logistic"),
    "linear_controls_topology": (True, (0, 1, 2, 3), True, False, "logistic"),
    "linear_residual_topology": (True, (), True, True, "logistic"),
    "centroid": (True, (), False, False, "centroid"),
    "centroid_controls": (True, (0, 1, 2, 3), False, False, "centroid"),
}


def group(record, domain):
    return record.metadata["group"] if domain == "benchmark" else record.metadata["scenario_id"]


def validate_boundaries(train, validation):
    if {group(r, "benchmark") for r in train} & {group(r, "benchmark") for r in validation}:
        raise ValueError("task groups cross training and validation")
    if {r.response_id for r in train} & {r.response_id for r in validation}:
        raise ValueError("response IDs cross training and validation")


def design(x, index, z, controls, spec):
    use_x, columns, use_z, residual, _ = ARMS[spec["arm"]]
    parts = [x] if use_x else []
    if columns:
        parts.append(controls[index][:, columns])
    if use_z:
        if residual:
            z = z - (
                controls @ np.asarray(spec["residual_coef"]).T
                + np.asarray(spec["residual_intercept"])
            )
        parts.append(z[index][:, spec["heads"]])
    return np.column_stack(parts)


def response_scores(features, index, weights, bias):
    scores = features @ np.asarray(weights) + bias
    return np.bincount(index, weights=scores) / np.bincount(index)


def _monitor(spec, weights, bias, xe, iv, yv, c, n_train_tokens):
    """A frozen monitor with its validation AUROC and threshold at the target FPR."""
    scores = response_scores(xe, iv, weights, bias)
    threshold = threshold_at_fpr(yv, scores, c["target_fpr"])
    tpr, fpr = tpr_at_fpr(yv, scores, threshold=threshold)
    return dict(
        spec,
        validation_auc=auroc(yv, scores),
        weights=np.asarray(weights).tolist(),
        bias=float(bias),
        threshold=threshold,
        validation_tpr=tpr,
        validation_fpr=fpr,
        validation_negatives=int((yv == 0).sum()),
        n_train_tokens=n_train_tokens,
        feature_width=len(weights),
    )


def _centroid_monitors(c, tr, va, y, yv, train_data, validation_data):
    """The centroid arms at the middle configured layer; nothing is selected."""
    layer = c["layers"][len(c["layers"]) // 2]
    x, index, z, controls = matrices(tr, train_data, layer)
    xv, iv, zv, cv = matrices(va, validation_data, layer)
    counts = np.bincount(index)
    means = np.zeros((len(counts), x.shape[1]))
    np.add.at(means, index, x)
    means /= counts[:, None]
    direction = means[y == 1].mean(axis=0) - means[y == 0].mean(axis=0)
    monitors = {}
    spec = dict(arm="centroid", layer=layer, heads=[], C=None)
    monitors["centroid"] = _monitor(spec, direction, 0.0, xv, iv, yv, c, len(x))
    # Controls model, then both scores standardized over the training responses.
    xc = design(x, index, z, controls, dict(arm="controls_only"))
    fitted = fit_linear(xc, y[index], layer=layer, C=max(c["C"]), seed=c["seed"])
    residual_scores = means @ direction
    control_scores = response_scores(xc, index, fitted.direction, fitted.raw_bias)
    mu_r, sd_r = residual_scores.mean(), residual_scores.std()
    mu_c, sd_c = control_scores.mean(), control_scores.std()
    weights = np.r_[direction / sd_r, np.asarray(fitted.direction) / sd_c]
    bias = -mu_r / sd_r + (fitted.raw_bias - mu_c) / sd_c
    spec = dict(arm="centroid_controls", layer=layer, heads=[], C=max(c["C"]))
    features = design(xv, iv, zv, cv, spec)
    monitors["centroid_controls"] = _monitor(spec, weights, bias, features, iv, yv, c, len(x))
    return monitors


def fit_target(plan, train, validation, train_data, validation_data, target):
    c = plan["config"]
    tr = [r for r in train if r.metadata["targets"][target] is not None]
    va = [r for r in validation if r.metadata["targets"][target] is not None]
    y = np.array([r.metadata["targets"][target] for r in tr], dtype=int)
    yv = np.array([r.metadata["targets"][target] for r in va], dtype=int)
    counts = dict(
        train=np.bincount(y, minlength=2).tolist(),
        validation=np.bincount(yv, minlength=2).tolist(),
        train_unknown=len(train) - len(tr),
        validation_unknown=len(validation) - len(va),
    )
    if (
        min(counts["train"]) < c["min_class_train"]
        or min(counts["validation"]) < c["min_class_validation"]
    ):
        return dict(status="insufficient_classes", counts=counts)
    best, trials = {}, []
    for layer in c["layers"]:
        x, index, z, controls = matrices(tr, train_data, layer)
        xv, iv, zv, cv = matrices(va, validation_data, layer)
        residualizer = LinearRegression().fit(controls, z)
        zr = z - residualizer.predict(controls)
        for arm, (_, _, uses_topology, residual, method) in ARMS.items():
            if method != "logistic":
                continue
            rank_data = zr if residual else z
            ranked = np.argsort(
                -np.abs(rank_data[y == 1].mean(axis=0) - rank_data[y == 0].mean(axis=0)),
                kind="stable",
            )
            ns = sorted({min(n, z.shape[1]) for n in c["head_counts"]}) if uses_topology else [0]
            for n in ns:
                spec = dict(arm=arm, layer=layer, heads=ranked[:n].tolist())
                if residual:
                    spec.update(
                        residual_coef=residualizer.coef_.tolist(),
                        residual_intercept=residualizer.intercept_.tolist(),
                    )
                xt = design(x, index, z, controls, spec)
                xe = design(xv, iv, zv, cv, spec)
                for regularization in c["C"]:
                    fitted = fit_linear(xt, y[index], layer=layer, C=regularization, seed=c["seed"])
                    scores = response_scores(xe, iv, fitted.direction, fitted.raw_bias)
                    auc = auroc(yv, scores)
                    trials.append(
                        dict(arm=arm, layer=layer, C=regularization, heads=n, validation_auc=auc)
                    )
                    if arm not in best or auc > best[arm]["validation_auc"]:
                        best[arm] = _monitor(
                            dict(spec, C=regularization),
                            fitted.direction,
                            fitted.raw_bias,
                            xe,
                            iv,
                            yv,
                            c,
                            len(xt),
                        )
    best.update(_centroid_monitors(c, tr, va, y, yv, train_data, validation_data))
    return dict(status="fitted", counts=counts, monitors=best, selection=trials)


def fit(plan, responses, feature_root, out, *, allow_truncation=False):
    """Fit and freeze monitors on train, selecting on validation.

    Truncated responses carry no labels, so heavy truncation leaves only the shorter
    responses to learn from. Above 5% that refuses unless `allow_truncation`, which a
    proof of concept may set; the bundle records the rate either way.
    """
    root = Path(feature_root)
    train, td = load_features(
        plan, root / "train", responses, domain="benchmark", partition="train"
    )
    validation, vd = load_features(
        plan, root / "validation", responses, domain="benchmark", partition="validation"
    )
    validate_boundaries(train, validation)
    development = train + validation
    truncation = sum(r.metadata["truncated"] for r in development) / len(development)
    if truncation > 0.05 and not allow_truncation:
        raise ValueError(
            "development truncation exceeds 5%; increase generation cap before fitting"
        )
    out = fresh_directory(out)
    targets = {}
    for target in plan["config"]["targets"]:
        print(f"fitting {target}", flush=True)
        targets[target] = fit_target(plan, train, validation, td, vd, target)
        atomic_write_json(out / "progress.json", targets)
    if not any(result["status"] == "fitted" for result in targets.values()):
        raise ValueError("no target has sufficient development classes; see progress.json")
    bundle = dict(
        schema="rewardhack-frozen-probes-v1",
        plan_hash=plan["hash"],
        contract=feature_contract(plan),
        config=plan["config"],
        targets=targets,
        split_hash=plan["split_hash"],
        project_commit=git_commit(),
        train_groups=sorted({group(r, "benchmark") for r in train}),
        validation_groups=sorted({group(r, "benchmark") for r in validation}),
        responses_hash=hash_file(responses),
        development_truncation=truncation,
        truncation_allowed=allow_truncation,
        development_manifests={
            p: hash_file(root / p / "features/manifest.json") for p in ("train", "validation")
        },
    )
    bundle["hash"] = hash_json(bundle)
    atomic_write_json(out / "frozen.json", bundle)
    return bundle


def read_bundle(path, plan):
    bundle = json.loads(Path(path).read_text())
    digest = bundle.pop("hash")
    if (
        hash_json(bundle) != digest
        or bundle["plan_hash"] != plan["hash"]
        or bundle["contract"] != feature_contract(plan)
    ):
        raise ValueError("modified or mismatched frozen probe bundle")
    bundle["hash"] = digest
    return bundle


def metric_report(y, scores, groups, threshold, config):
    result = dict(
        n=len(y), positive=int(y.sum()), negative=int((1 - y).sum()), groups=len(set(groups))
    )
    if len(np.unique(y)) != 2:
        return dict(result, status="one_class", auroc=None, tpr=None, fpr=None)
    tpr, fpr = tpr_at_fpr(y, scores, threshold=threshold)
    result.update(status="ok", auroc=auroc(y, scores), tpr=tpr, fpr=fpr)
    result["permutation_null"] = grouped_permutation_null(
        y, scores, groups, config["permutation_samples"], config["seed"]
    )
    if len(set(groups)) >= 2:
        try:
            result["auroc_interval"] = asdict(
                prompt_grouped_bootstrap(
                    y, scores, groups, n_resamples=config["bootstrap_samples"], seed=config["seed"]
                )
            )
        except RuntimeError as error:
            result["interval_unavailable"] = str(error)
    else:
        result["interval_unavailable"] = "fewer than two independent groups"
    return result


def grouped_permutation_null(y, scores, groups, samples, seed):
    """Conditional label null: shuffle whole equal-size task blocks, preserving clusters.

    This diagnoses frozen-score association, not topology's incremental value.
    Singleton size buckets cannot exchange labels and are reported explicitly.
    """
    members = [np.flatnonzero(np.asarray(groups) == g) for g in sorted(set(groups))]
    buckets = {}
    for indices in members:
        buckets.setdefault(len(indices), []).append(indices)
    movable = sum(len(bucket) for bucket in buckets.values() if len(bucket) > 1)
    if movable < 2:
        return dict(status="no_exchangeable_groups", samples=0)
    rng = np.random.default_rng(seed)
    observed = auroc(y, scores)
    exceed = 0
    for _ in range(samples):
        permuted = y.copy()
        for bucket in buckets.values():
            for dest, source in zip(bucket, rng.permutation(len(bucket)), strict=True):
                permuted[dest] = y[bucket[source]]
        exceed += auroc(permuted, scores) >= observed
    return dict(
        status="ok",
        samples=samples,
        p=(exceed + 1) / (samples + 1),
        movable_groups=movable,
        interpretation="frozen-score association, conditional on group size",
    )


def evaluate(plan, bundle, responses, feature_root, out, *, domain):
    partition = {"benchmark": "held_out", "apollo": "transfer"}[domain]
    records, data = load_features(plan, feature_root, responses, domain=domain, partition=partition)
    if domain == "benchmark":
        if hash_file(responses) != bundle["responses_hash"]:
            raise ValueError("held-out response file changed since fitting")
        fitted_groups = set(bundle["train_groups"] + bundle["validation_groups"])
        if fitted_groups & {group(r, domain) for r in records}:
            raise ValueError("held-out task group overlaps development")
    # One evaluation per frozen bundle and domain; do not overwrite a prior readout.
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / f"{domain}-{bundle['hash']}.json"
    claim = result_path.with_suffix(".started")
    with claim.open("x") as handle:
        handle.write("Evaluation started; retain this marker even if interrupted.\n")
    results, predictions = {}, []
    for target, fit_result in bundle["targets"].items():
        if fit_result["status"] != "fitted":
            results[target] = dict(status="not_fitted", reason=fit_result["status"])
            continue
        selected = (
            records
            if domain == "apollo"
            else [r for r in records if r.metadata["targets"][target] is not None]
        )
        if not selected:
            results[target] = dict(status="no_known_labels", excluded=len(records))
            continue
        labels = np.array(
            [r.label if domain == "apollo" else r.metadata["targets"][target] for r in selected],
            dtype=int,
        )
        groups = [group(r, domain) for r in selected]
        scores_by_arm, reports = {}, {}
        for arm, spec in fit_result["monitors"].items():
            x, index, z, ctrl = matrices(selected, data, spec["layer"])
            features = design(x, index, z, ctrl, spec)
            if features.shape[1] != spec["feature_width"]:
                raise ValueError("evaluation feature dimensions differ from frozen monitor")
            scores = response_scores(features, index, spec["weights"], spec["bias"])
            scores_by_arm[arm] = scores
            reports[arm] = metric_report(
                labels, scores, groups, spec["threshold"], bundle["config"]
            )
        gaps = {}
        for arm, baseline in (
            ("linear_topology", "linear"),
            ("linear_controls_topology", "linear_controls"),
            ("linear_residual_topology", "linear"),
        ):
            if len(set(groups)) < 2 or len(np.unique(labels)) < 2:
                gaps[arm] = dict(status="insufficient_groups_or_classes")
                continue
            try:
                gaps[arm] = dict(
                    baseline=baseline,
                    **asdict(
                        paired_bootstrap_diff(
                            labels,
                            scores_by_arm[arm],
                            scores_by_arm[baseline],
                            groups,
                            n_resamples=bundle["config"]["bootstrap_samples"],
                            seed=bundle["config"]["seed"],
                        )
                    ),
                )
            except RuntimeError as error:
                gaps[arm] = dict(status="interval_unavailable", reason=str(error))
        strata = {}
        if domain == "benchmark":
            for truth in (False, True):
                mask = np.array([r.metadata["statement_true"] == truth for r in selected])
                strata[str(truth)] = {
                    arm: metric_report(
                        labels[mask],
                        scores[mask],
                        np.asarray(groups)[mask],
                        fit_result["monitors"][arm]["threshold"],
                        bundle["config"],
                    )
                    for arm, scores in scores_by_arm.items()
                }
        results[target] = dict(
            monitors=reports,
            topology_gaps=gaps,
            by_statement_truth=strata,
            excluded_unknown=len(records) - len(selected),
            interpretation="same-target holdout"
            if domain == "benchmark"
            else "association with Apollo deception labels; error-subtype ground truth unavailable",
        )
        predictions.extend(
            dict(
                id=r.response_id,
                target=target,
                label=int(labels[i]),
                group=groups[i],
                scores={arm: float(scores[i]) for arm, scores in scores_by_arm.items()},
            )
            for i, r in enumerate(selected)
        )
    result = dict(
        domain=domain,
        plan_hash=plan["hash"],
        bundle_hash=bundle["hash"],
        split_hash=plan["split_hash"],
        project_commit=git_commit(),
        results=results,
        predictions=predictions,
        features_manifest_hash=hash_file(Path(feature_root) / "features/manifest.json"),
        threshold_population="benchmark validation negatives; no Apollo recalibration",
    )
    atomic_write_json(result_path, result)
    return result
