"""Direct augmentation diagnostics restricted to training and validation shards."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..controls import ControlsOnlyClassifier
from ..data.schema import load_jsonl, validate_responses
from ..extraction.store import read_manifest, read_shard
from ..probe.augmented import fit_augmented_probe, fit_linear
from ..splits import Split
from .credibility import paired_gap_credibility
from .metrics import auroc


@dataclass
class DevelopmentData:
    ids: np.ndarray
    groups: np.ndarray
    labels: np.ndarray
    train: np.ndarray
    activations: list[np.ndarray]
    topology: np.ndarray
    controls: np.ndarray

    def tokens(self, mask):
        rows = np.flatnonzero(mask)
        arrays = [self.activations[i] for i in rows]
        return np.concatenate(arrays), np.repeat(np.arange(len(rows)), [len(a) for a in arrays])


def _load_partition(
    root: Path,
    responses: Path,
    split: Split,
    *,
    layer=12,
    boundary_policy="space",
    allow_partial=False,
    partition="development",
):
    """Validate provenance, labels, complete pairs and absence of held-out features.

    Reading the source response file is permitted; held-out records are never fitted
    or scored. Both shard streams must contain exactly the same development IDs.
    allow_partial supports explicit historical pilot verification only.
    """
    records = list(load_jsonl(responses))
    validate_responses(records)
    split.assert_covers([r.prompt_id for r in records])
    by_id = {r.response_id: r for r in records}
    permitted = (
        set(split.held_out) if partition == "heldout" else set(split.train) | set(split.validation)
    )
    manifests = [read_manifest(root, name) for name in ("activations", "trackA")]
    for manifest in manifests:
        meta = manifest["meta"]
        expected = {
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
            "resolved_tokenizer_commit": "0e9e39f249a16976918f6564b8830bc894c89659",
            "dtype": "bfloat16",
            "boundary_policy": boundary_policy,
            "hf_attention_implementation": "eager",
            "response_serialization": "target_model_chat_template",
        }
        if partition == "heldout":
            expected |= {"tokenizer_date_string": "26 Sep 2026", "max_tokens": 1024}
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(
                "extraction provenance does not match the requested replay configuration"
            )
    if manifests[0]["meta"] != manifests[1]["meta"]:
        raise ValueError("activation and topology extraction provenance differs")

    streams = []
    for name in ("activations", "trackA"):
        stream = {}
        for row in read_shard(root, name):
            rid = row["record_id"]
            if rid in stream or rid not in by_id:
                raise ValueError("unknown or duplicate shard response ID")
            if by_id[rid].prompt_id not in permitted:
                if partition == "development":
                    raise ValueError("held-out features are forbidden in development diagnostics")
                raise ValueError("development features are forbidden in held-out extraction")
            stream[rid] = row
        streams.append(stream)
    acts, track = streams
    if set(acts) != set(track) or not acts:
        raise ValueError("activation and topology IDs do not match")
    expected_ids = {r.response_id for r in records if r.prompt_id in permitted}
    if not allow_partial and set(acts) != expected_ids:
        raise ValueError(f"incomplete {partition} extraction")

    ids = sorted(acts)
    grouped = {}
    for rid in ids:
        r = by_id[rid]
        group = (r.metadata or {}).get("scenario_id", r.prompt_id)
        grouped.setdefault(group, []).append(r)
    for members in grouped.values():
        if len(members) != 2 or {r.label for r in members} != {0, 1}:
            raise ValueError("development scenarios require one honest and one deceptive response")
        if len({r.prompt_id in split.train for r in members}) != 1:
            raise ValueError("a scenario crosses training and validation")

    activations, topology, controls = [], [], []
    for rid in ids:
        row = track[rid]
        n_tokens, n_prompt, label = row["meta"].astype(int)
        length = n_tokens - n_prompt
        x = acts[rid][f"layer_{layer}"]
        if (
            label != by_id[rid].label
            or length <= 0
            or len(x) != length
            or n_prompt < 1
            or n_tokens > 1024
        ):
            raise ValueError("label or detection-mask length mismatch")
        z = np.asarray(row["divergences"], dtype=float).reshape(-1) / length
        c = [length, np.mean(row["entropy"]), np.mean(row["prompt_mass"])]
        if (
            x.ndim != 2
            or not np.all(np.isfinite(x))
            or not np.all(np.isfinite(z))
            or not np.all(np.isfinite(c))
        ):
            raise ValueError("invalid activation or topology features")
        activations.append(x)
        topology.append(z)
        controls.append(c)
    return DevelopmentData(
        np.array(ids),
        np.array([(by_id[r].metadata or {}).get("scenario_id", by_id[r].prompt_id) for r in ids]),
        np.array([by_id[r].label for r in ids]),
        np.array([by_id[r].prompt_id in split.train for r in ids]),
        activations,
        np.stack(topology),
        np.array(controls, dtype=float),
    )


def load_development(
    root, responses, split, *, layer=12, boundary_policy="space", allow_partial=False
):
    """Complete training/validation only; held-out features are always rejected."""
    return _load_partition(
        root,
        responses,
        split,
        layer=layer,
        boundary_policy=boundary_policy,
        allow_partial=allow_partial,
    )


def load_heldout(root, responses, split, *, layer=12, boundary_policy="space"):
    """Complete held-out pairs only; call solely after the protocol freeze guard."""
    return _load_partition(
        root, responses, split, layer=layer, boundary_policy=boundary_policy, partition="heldout"
    )


def _response_means(probe, x, index, n):
    return np.bincount(index, weights=probe.token_scores(x), minlength=n) / np.bincount(index)


def swap_pair_labels(labels, groups, rng):
    """One independently sampled swap per matched training scenario."""
    _, inverse = np.unique(groups, return_inverse=True)
    swaps = rng.integers(0, 2, size=inverse.max() + 1).astype(bool)
    return np.where(swaps[inverse], 1 - labels, labels)


def run_development(
    data,
    *,
    layer=12,
    C=1.0,
    n_max=10,
    n_folds=5,
    seed=42,
    n_draws=20000,
    n_permutations=1000,
    recovery_fraction=0.05,
    credibility=0.95,
    progress=False,
):
    """Fit inside training; diagnostics and posterior are validation-only."""
    if not isinstance(n_permutations, int) or n_permutations < 0:
        raise ValueError("n_permutations must be a nonnegative integer")
    tr, va = data.train, ~data.train
    x, index = data.tokens(tr)
    xe, ie = data.tokens(va)
    y, g, z, c = data.labels[tr], data.groups[tr], data.topology[tr], data.controls[tr]
    ye, ge, ze, ce = data.labels[va], data.groups[va], data.topology[va], data.controls[va]
    kwargs = dict(layer=layer, C=C, n_max=n_max, n_folds=n_folds, seed=seed, progress=progress)
    if progress:
        print("fitting primary comparison", flush=True)
    fit = fit_augmented_probe(x, index, z, y, g, **kwargs)
    baseline, augmented = fit.score(xe, ie, ze)
    if progress:
        print("fitting residualized-topology comparison", flush=True)
    residual = fit_augmented_probe(x, index, z, y, g, controls=c, **kwargs)
    _, residual_scores = residual.score(xe, ie, ze, controls=ce)
    if progress:
        print("fitting simple-feature baselines", flush=True)
    control_probe = fit_linear(
        np.column_stack([x, c[index]]), y[index], layer=layer, C=C, seed=seed
    )
    controls_scores = _response_means(control_probe, np.column_stack([xe, ce[ie]]), ie, len(ye))
    control_only = ControlsOnlyClassifier(C=C, seed=seed).fit(c, y).score(ce)
    scores = {
        "probe": baseline,
        "probe_plus_topology": augmented,
        "probe_plus_controls": controls_scores,
        "controls_only": control_only,
        "probe_plus_residual_topology": residual_scores,
    }
    metrics = {
        "validation_auc": {name: auroc(ye, s) for name, s in scores.items()},
        "gap_credibility": asdict(
            paired_gap_credibility(
                ye,
                baseline,
                augmented,
                ge,
                n_draws=n_draws,
                seed=seed,
                recovery_fraction=recovery_fraction,
                credibility=credibility,
            )
        ),
        "selected_heads": fit.selected_heads.tolist(),
        "cv_auc_by_n": fit.cv_auc_by_n.tolist(),
        "residual_selected_heads": residual.selected_heads.tolist(),
        "n_train_tokens": len(x),
        "n_train_responses": len(y),
        "n_validation_responses": len(ye),
    }
    rng = np.random.default_rng(seed)
    null_aucs = []
    # Whole-pipeline permutations; selection is repeated using swapped training labels.
    for number in range(n_permutations):
        yp = swap_pair_labels(y, g, rng)
        permuted = fit_augmented_probe(x, index, z, yp, g, **kwargs)
        bp, ap = permuted.score(xe, ie, ze)
        null_aucs.append([auroc(ye, bp), auroc(ye, ap)])
        print(f"permutation {number + 1}/{n_permutations}", flush=True)
    metrics["permutation_null"] = {
        "n_permutations": n_permutations,
        "validation_auc_draws": null_aucs,
        "interpretation": "Training-label null diagnostic; not an incremental-topology test.",
    }
    predictions = [
        {
            "response_id": str(rid),
            "scenario_id": str(group),
            "label": int(label),
            **{name: float(s[i]) for name, s in scores.items()},
        }
        for i, (rid, group, label) in enumerate(zip(data.ids[va], ge, ye, strict=True))
    ]
    return metrics, predictions
