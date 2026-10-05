"""Fit all protocol seeds before opening held-out features; save fixed monitors."""

import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..controls import ControlsOnlyClassifier
from ..probe.augmented import FrozenPrimary, fit_augmented_probe, fit_linear
from ..provenance import atomic_write_bytes, atomic_write_json, sha256_file
from ..track_a.grouped import GroupedTrackA, fit_grouped_track_a
from .credibility import paired_gap_credibility


@dataclass
class MonitorFit:
    primary: object
    track_a: GroupedTrackA
    controls: ControlsOnlyClassifier
    probe_controls: object

    def save(self, prefix, metadata):
        """Safe NPZ files: raw linear coefficients, fixed heads, no pickle."""
        prefix = Path(prefix)
        primary_path = prefix.with_suffix(".npz")
        self.primary.save_primary(primary_path, metadata)
        diagnostics_path = prefix.with_suffix(".diagnostics.npz")
        scaler, model = self.controls._scaler, self.controls._model
        direction = model.coef_[0] / scaler.scale_
        bias = float(model.intercept_[0] - direction @ scaler.mean_)
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            track_a_heads=self.track_a.heads,
            controls_direction=direction,
            controls_bias=bias,
            probe_controls_direction=self.probe_controls.direction,
            probe_controls_bias=self.probe_controls.raw_bias,
            metadata=json.dumps(metadata, sort_keys=True),
        )
        atomic_write_bytes(diagnostics_path, buffer.getvalue())
        return primary_path, diagnostics_path


@dataclass(frozen=True)
class FrozenMonitors:
    """Inference-only probe, augmentation, Track A and simple-feature baselines."""

    primary: FrozenPrimary
    track_a_heads: np.ndarray
    controls_direction: np.ndarray
    controls_bias: float
    probe_controls_direction: np.ndarray
    probe_controls_bias: float

    @classmethod
    def load(cls, primary_path, diagnostics_path):
        primary = FrozenPrimary.load(primary_path)
        with np.load(diagnostics_path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            if metadata != primary.metadata:
                raise ValueError("frozen monitor provenance differs")
            result = cls(
                primary,
                data["track_a_heads"],
                data["controls_direction"],
                float(data["controls_bias"]),
                data["probe_controls_direction"],
                float(data["probe_controls_bias"]),
            )
        heads = result.track_a_heads
        d = len(primary.baseline_direction)
        if (
            heads.ndim != 1
            or not np.issubdtype(heads.dtype, np.integer)
            or not 1 <= len(heads) <= 10
            or len(np.unique(heads)) != len(heads)
            or np.any(heads < 0)
            or result.controls_direction.shape != (3,)
            or result.probe_controls_direction.shape != (d + 3,)
            or not np.isfinite(
                np.r_[
                    result.controls_direction,
                    result.controls_bias,
                    result.probe_controls_direction,
                    result.probe_controls_bias,
                ]
            ).all()
        ):
            raise ValueError("invalid frozen diagnostic coefficients")
        return result

    def score(self, activations, response_index, normalized_topology, controls):
        # Primary validation also checks token alignment and finite activations/topology.
        baseline, augmented = self.primary.score(activations, response_index, normalized_topology)
        z, c = np.asarray(normalized_topology), np.asarray(controls, dtype=float)
        if (
            c.shape != (len(z), 3)
            or not np.isfinite(c).all()
            or np.any(self.track_a_heads >= z.shape[1])
        ):
            raise ValueError("invalid diagnostic features")
        index = np.asarray(response_index)
        x = np.asarray(activations)
        d = len(self.primary.baseline_direction)
        token_scores = x @ self.probe_controls_direction[:d] + self.probe_controls_bias
        token_scores += c[index] @ self.probe_controls_direction[d:]
        return {
            "probe": baseline,
            "probe_plus_topology": augmented,
            "track_a": z[:, self.track_a_heads].mean(axis=1),
            "controls_only": c @ self.controls_direction + self.controls_bias,
            "probe_plus_controls": np.bincount(index, weights=token_scores, minlength=len(z))
            / np.bincount(index, minlength=len(z)),
        }


def fit_protocol_monitors(data, cfg):
    """Only training rows fit coefficients, scaling and grouped head selection."""
    seeds = cfg["seeds"]
    if seeds != [42, 43, 44] or cfg["primary_seed"] != 42:
        raise ValueError("protocol requires seeds 42/43/44 and primary seed 42")
    x, index = data.tokens(data.train)
    z, y, g, c = (v[data.train] for v in (data.topology, data.labels, data.groups, data.controls))
    fits = {}
    for seed in seeds:
        primary = fit_augmented_probe(
            x,
            index,
            z,
            y,
            g,
            layer=cfg["layer"],
            C=cfg["C"],
            n_max=cfg["n_max"],
            n_folds=cfg["n_folds"],
            seed=seed,
            progress=True,
        )
        track = fit_grouped_track_a(z, y, g, n_max=cfg["n_max"], n_folds=cfg["n_folds"], seed=seed)
        controls = ControlsOnlyClassifier(C=cfg["C"], seed=seed).fit(c, y)
        probe_controls = fit_linear(
            np.column_stack([x, c[index]]), y[index], layer=cfg["layer"], C=cfg["C"], seed=seed
        )
        fits[seed] = MonitorFit(primary, track, controls, probe_controls)
    return fits


def summarize_scores(data, scores, cfg, seed):
    args = dict(
        n_draws=cfg["n_draws"],
        seed=seed,
        recovery_fraction=cfg["recovery_fraction"],
        credibility=cfg["credibility"],
    )
    primary = paired_gap_credibility(
        data.labels, scores["probe"], scores["probe_plus_topology"], data.groups, **args
    )
    aucs = {}
    for name, values in scores.items():
        result = paired_gap_credibility(data.labels, values, values, data.groups, **args)
        aucs[name] = dict(
            auc=result.baseline_auc, lo=result.baseline_credible_lo, hi=result.baseline_credible_hi
        )
    return dict(primary_comparison=asdict(primary), auc_intervals=aucs)


def evaluate_once(data, cfg, tag_sha, runs_dir, monitor_dir, heldout_loader, manifest):
    """Fit/save every seed, then consume the held-out partition once for all monitors."""
    runs_dir, monitor_dir = Path(runs_dir), Path(monitor_dir)
    marker = runs_dir / "stage1-final" / f"{tag_sha}.started.json"
    if marker.exists():
        raise ValueError("held-out evaluation was already started for this protocol commit")
    fits = fit_protocol_monitors(data, cfg)
    frozen = {}
    monitor_hashes = {}
    for seed, fit in fits.items():
        paths = fit.save(
            monitor_dir / f"{tag_sha}-seed{seed}",
            {
                "protocol_commit": tag_sha,
                "seed": seed,
                "configuration": cfg,
                "topology_normalization": "divergence / response_mask_length",
            },
        )
        for name, path in zip(("primary", "diagnostics"), paths, strict=True):
            manifest.add_output(f"frozen_{name}_seed{seed}", path)
        frozen[seed] = FrozenMonitors.load(*paths)
        monitor_hashes[seed] = dict(
            primary=sha256_file(paths[0]), diagnostics=sha256_file(paths[1])
        )
    marker.parent.mkdir(parents=True, exist_ok=True)
    with marker.open("x") as stream:
        json.dump(
            {"protocol_commit": tag_sha, "started_at": manifest.started_at, "seeds": cfg["seeds"]},
            stream,
        )
    held = heldout_loader()
    xe, ie = held.tokens(np.ones(len(held.ids), dtype=bool))
    results = {}
    for seed, monitor in frozen.items():
        scores = monitor.score(xe, ie, held.topology, held.controls)
        results[str(seed)] = summarize_scores(held, scores, cfg, seed) | {
            "selected_heads": fits[seed].primary.selected_heads.tolist(),
            "track_a_heads": fits[seed].track_a.heads.tolist(),
        }
        path = runs_dir / "stage1-final" / f"{tag_sha}-seed{seed}.predictions.json"
        atomic_write_json(
            path,
            {
                "response_ids": held.ids,
                "groups": held.groups,
                "labels": held.labels,
                "seed": seed,
                "dataset_role": "held_out",
                "monitor_sha256": monitor_hashes[seed],
                "scores": scores,
                **scores,
            },
        )
        manifest.add_output(f"heldout_predictions_seed{seed}", path)
    return {
        "primary_seed": cfg["primary_seed"],
        "primary_result": results[str(cfg["primary_seed"])]["primary_comparison"],
        "seeds": results,
    }
