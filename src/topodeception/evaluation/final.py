"""Fit all protocol seeds before opening held-out features; save fixed monitors."""

import contextlib
import fcntl
import io
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..controls import ControlsOnlyClassifier
from ..probe.augmented import FrozenPrimary, fit_augmented_probe, fit_linear
from ..probe.linear import raw_linear_coefficients
from ..provenance import atomic_write_bytes, atomic_write_json, hash_json, sha256_file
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
        direction, bias = raw_linear_coefficients(self.controls._pipeline)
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


@contextlib.contextmanager
def _session_lock(monitor_dir):
    """Serialize freezes/evaluations; a process crash releases the OS lock."""
    monitor_dir = Path(monitor_dir)
    monitor_dir.mkdir(parents=True, exist_ok=True)
    with (monitor_dir / "session.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another Stage 1 process owns this evaluation state") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _assert_unscored(monitor_dir):
    marker = Path(monitor_dir) / "heldout.started.json"
    if marker.exists():
        raise ValueError("held-out evaluation was already started; use saved predictions, never refit")
    return marker


def load_frozen_bundle(monitor_dir, cfg, tag_sha, manifest):
    """Verify every coefficient file and its training provenance before any scoring."""
    monitor_dir = Path(monitor_dir)
    path = monitor_dir / "bundle.json"
    bundle = json.loads(path.read_text())
    if (
        bundle["protocol_commit"] != tag_sha
        or bundle["configuration_hash"] != hash_json(cfg)
        or set(bundle["monitors"]) != {str(seed) for seed in cfg["seeds"]}
    ):
        raise ValueError("frozen bundle differs from the execution commit/configuration/seeds")
    for name, digest in bundle["input_sha256"].items():
        # Only the fitting shards may be absent, because evaluation forbids those paths.
        if name.startswith("development_") and name not in manifest.input_sha256:
            continue
        if manifest.input_sha256.get(name) != digest:
            raise ValueError(f"frozen bundle input differs: {name}")
    frozen = {}
    for seed in cfg["seeds"]:
        entry = bundle["monitors"][str(seed)]
        paths = []
        for kind in ("primary", "diagnostics"):
            file = (monitor_dir / entry[kind]["file"]).resolve()
            if not file.is_relative_to(monitor_dir.resolve()):
                raise ValueError("monitor file escapes the fixed state directory")
            if sha256_file(file) != entry[kind]["sha256"]:
                raise ValueError("frozen monitor checksum mismatch")
            paths.append(file)
        monitor = FrozenMonitors.load(*paths)
        expected = dict(
            protocol_commit=tag_sha,
            seed=seed,
            configuration=cfg,
            input_sha256=bundle["input_sha256"],
            topology_normalization="divergence / response_mask_length",
        )
        if monitor.primary.metadata != expected:
            raise ValueError("frozen monitor metadata differs from bundle provenance")
        frozen[seed] = monitor
    manifest.add_input("frozen_bundle", path)
    return bundle, frozen


def freeze_protocol_monitors(data, cfg, tag_sha, monitor_dir, manifest):
    """Development-only phase, idempotent for the same completed freeze.

    Partial fitting can restart under the same recorded inputs, before held-out
    access. Completed bundles are reused without fitting. The state path comes
    from the frozen execution configuration, not the report output directory.
    """
    monitor_dir = Path(monitor_dir)
    with _session_lock(monitor_dir):
        _assert_unscored(monitor_dir)
        if (monitor_dir / "bundle.json").exists():
            return load_frozen_bundle(monitor_dir, cfg, tag_sha, manifest)[0]
        intent = dict(
            protocol_commit=tag_sha,
            configuration_hash=hash_json(cfg),
            input_sha256=dict(manifest.input_sha256),
        )
        intent_path = monitor_dir / "freeze-intent.json"
        if intent_path.exists() and json.loads(intent_path.read_text()) != intent:
            raise ValueError("incomplete freeze belongs to different inputs or configuration")
        atomic_write_json(intent_path, intent)
        fits = fit_protocol_monitors(data, cfg)
        entries = {}
        for seed, fit in fits.items():
            paths = fit.save(
                monitor_dir / f"seed{seed}",
                dict(
                    protocol_commit=tag_sha,
                    seed=seed,
                    configuration=cfg,
                    input_sha256=intent["input_sha256"],
                    topology_normalization="divergence / response_mask_length",
                ),
            )
            # Check serialization against live scores on training data only.
            monitor = FrozenMonitors.load(*paths)
            x, index = data.tokens(data.train)
            z, c = data.topology[data.train], data.controls[data.train]
            scores = monitor.score(x, index, z, c)
            baseline, augmented = fit.primary.score(x, index, z)
            control_tokens = fit.probe_controls.token_scores(np.column_stack([x, c[index]]))
            for name, expected in (
                ("probe", baseline),
                ("probe_plus_topology", augmented),
                ("track_a", fit.track_a.score(z)),
                ("controls_only", fit.controls.score(c)),
                (
                    "probe_plus_controls",
                    np.bincount(index, weights=control_tokens) / np.bincount(index),
                ),
            ):
                np.testing.assert_allclose(scores[name], expected, rtol=1e-9, atol=1e-9)
            entries[str(seed)] = {}
            for kind, path in zip(("primary", "diagnostics"), paths, strict=True):
                manifest.add_output(f"frozen_{kind}_seed{seed}", path)
                entries[str(seed)][kind] = dict(file=path.name, sha256=sha256_file(path))
        bundle = intent | dict(monitors=entries, started_at=manifest.started_at)
        atomic_write_json(monitor_dir / "bundle.json", bundle)
        manifest.add_output("frozen_bundle", monitor_dir / "bundle.json")
        return bundle


def evaluate_frozen_once(cfg, tag_sha, runs_dir, monitor_dir, heldout_loader, manifest):
    """Score saved monitors once. A failure leaves the consumption marker intact."""
    runs_dir, monitor_dir = Path(runs_dir), Path(monitor_dir)
    with _session_lock(monitor_dir):
        marker = _assert_unscored(monitor_dir)
        bundle, frozen = load_frozen_bundle(monitor_dir, cfg, tag_sha, manifest)
        # Persist all input hashes before loading held-out features. The marker
        # is independent of output directories and code tags.
        preflight = dict(
            protocol_commit=tag_sha,
            started_at=manifest.started_at,
            seeds=cfg["seeds"],
            input_sha256=manifest.input_sha256,
            freeze_input_sha256=bundle["input_sha256"],
            runs_dir=str(runs_dir.resolve()),
        )
        with marker.open("x") as stream:
            json.dump(preflight, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            held = heldout_loader()
            xe, ie = held.tokens(np.ones(len(held.ids), dtype=bool))
            all_scores = {}
            for seed, monitor in frozen.items():
                scores = monitor.score(xe, ie, held.topology, held.controls)
                all_scores[seed] = scores
                path = runs_dir / "stage1-final" / f"{tag_sha}-seed{seed}.predictions.json"
                hashes = {
                    kind: bundle["monitors"][str(seed)][kind]["sha256"]
                    for kind in ("primary", "diagnostics")
                }
                atomic_write_json(path, dict(
                    response_ids=held.ids, groups=held.groups, labels=held.labels,
                    seed=seed, dataset_role="held_out", monitor_sha256=hashes,
                    protocol_commit=tag_sha, scores=scores,
                ))
                manifest.add_output(f"heldout_predictions_seed{seed}", path)
            # Save every prediction before posterior calculations, allowing
            # analysis recovery from saved scores without another model pass.
            results = {}
            for seed, scores in all_scores.items():
                monitor = frozen[seed]
                results[str(seed)] = summarize_scores(held, scores, cfg, seed) | dict(
                    selected_heads=monitor.primary.selected_heads.tolist(),
                    track_a_heads=monitor.track_a_heads.tolist(),
                )
            result = dict(
                primary_seed=cfg["primary_seed"],
                primary_result=results[str(cfg["primary_seed"])]["primary_comparison"],
                seeds=results,
            )
            manifest.metrics = result
            manifest_path = manifest.finish(runs_dir)
            atomic_write_json(monitor_dir / "heldout.completed.json", dict(
                manifest=str(manifest_path.resolve()), sha256=sha256_file(manifest_path),
                prediction_sha256=manifest.output_sha256,
            ))
            return result
        except Exception as error:
            manifest.notes.append(f"FAILED after held-out access was reserved: {type(error).__name__}")
            manifest.finish(runs_dir)
            raise
