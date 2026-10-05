"""Direct linear augmentation of token activations with response topology.

Selection and fitting accept training data only. Caller must enforce the outer
split before passing inputs. No validation or held-out labels are needed here.
"""

import io
import json
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedGroupKFold

from ..evaluation.metrics import auroc
from ..provenance import atomic_write_bytes
from .linear import LinearProbe


@dataclass
class AugmentedFit:
    baseline: LinearProbe
    augmented: LinearProbe
    selected_heads: np.ndarray
    cv_auc_by_n: np.ndarray
    residualizer: LinearRegression | None = None

    def save_primary(self, path, metadata):
        """Freeze raw linear coefficients without pickle for Stage 2 replay."""
        if self.residualizer is not None:
            raise ValueError("save_primary requires the unresidualized primary comparison")
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            baseline_direction=self.baseline.direction,
            baseline_bias=self.baseline.raw_bias,
            augmented_direction=self.augmented.direction,
            augmented_bias=self.augmented.raw_bias,
            selected_heads=self.selected_heads,
            metadata=json.dumps(metadata, sort_keys=True),
        )
        atomic_write_bytes(path, buffer.getvalue())

    def score(self, activations, response_index, topology, controls=None):
        x, index, z = _inputs(activations, response_index, topology)
        if self.residualizer is not None:
            z = z - self.residualizer.predict(_controls(controls, len(z)))
        baseline = self.baseline.token_scores(x)
        augmented = self.augmented.token_scores(
            np.column_stack([x, z[index][:, self.selected_heads]])
        )
        counts = np.bincount(index, minlength=len(z))
        return tuple(
            np.bincount(index, weights=s, minlength=len(z)) / counts for s in (baseline, augmented)
        )


@dataclass(frozen=True)
class FrozenPrimary:
    """Inference-only Stage 1 coefficients for Stage 2; no fitting or scaling updates."""

    baseline_direction: np.ndarray
    baseline_bias: float
    augmented_direction: np.ndarray
    augmented_bias: float
    selected_heads: np.ndarray
    metadata: dict

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            result = cls(
                data["baseline_direction"],
                float(data["baseline_bias"]),
                data["augmented_direction"],
                float(data["augmented_bias"]),
                data["selected_heads"],
                json.loads(str(data["metadata"])),
            )
        if (
            result.baseline_direction.ndim != 1
            or result.augmented_direction.ndim != 1
            or result.selected_heads.ndim != 1
            or not np.issubdtype(result.selected_heads.dtype, np.integer)
            or len(result.augmented_direction)
            != len(result.baseline_direction) + len(result.selected_heads)
            or np.any(result.selected_heads < 0)
            or not np.all(
                np.isfinite(
                    np.r_[
                        result.baseline_direction,
                        result.augmented_direction,
                        result.baseline_bias,
                        result.augmented_bias,
                    ]
                )
            )
        ):
            raise ValueError("invalid frozen primary coefficients")
        return result

    def score(self, activations, response_index, normalized_topology):
        x, index, z = _inputs(activations, response_index, normalized_topology)
        if x.shape[1] != len(self.baseline_direction) or np.any(self.selected_heads >= z.shape[1]):
            raise ValueError("features differ from frozen primary dimensions")
        baseline = x @ self.baseline_direction + self.baseline_bias
        d = x.shape[1]
        augmented = x @ self.augmented_direction[:d] + self.augmented_bias
        augmented += z[index][:, self.selected_heads] @ self.augmented_direction[d:]
        counts = np.bincount(index, minlength=len(z))
        return tuple(
            np.bincount(index, weights=s, minlength=len(z)) / counts for s in (baseline, augmented)
        )


def _inputs(activations, response_index, topology):
    x, z = np.asarray(activations, dtype=float), np.asarray(topology, dtype=float)
    raw_index = np.asarray(response_index)
    if x.ndim != 2 or z.ndim != 2 or raw_index.ndim != 1:
        raise ValueError("activations/topology must be matrices and response_index a vector")
    if not np.issubdtype(raw_index.dtype, np.integer):
        raise ValueError("response_index must contain integers")
    index = raw_index.astype(int)
    if len(index) != len(x) or len(z) < 1 or z.shape[1] < 1:
        raise ValueError("unaligned or empty features")
    if np.any(index < 0) or np.any(index >= len(z)):
        raise ValueError("response_index out of range")
    if np.any(np.bincount(index, minlength=len(z)) == 0):
        raise ValueError("every response must have detection tokens")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(z)):
        raise ValueError("features must be finite")
    return x, index, z


def _rank(z, labels):
    separation = np.abs(z[labels == 1].mean(axis=0) - z[labels == 0].mean(axis=0))
    return np.argsort(-separation, kind="stable")


def fit_augmented_probe(
    activations,
    response_index,
    normalized_topology,
    labels,
    groups,
    *,
    layer=12,
    C=1.0,
    n_max=10,
    n_folds=5,
    seed=42,
    controls=None,
    progress=False,
):
    """Train both probes; select head count by training-only grouped CV.

    normalized_topology is per-head MTop-Div divided by detection-mask length.
    response_index maps each token row to a response row in labels/groups/topology.
    Token weighting and C match the baseline. Head ranking uses response labels,
    not repeated token labels, and is recomputed within each inner training fold.
    """
    x, index, z = _inputs(activations, response_index, normalized_topology)
    y, g = np.asarray(labels), np.asarray(groups)
    if y.ndim != 1 or g.ndim != 1 or len(y) != len(z) or len(g) != len(z):
        raise ValueError("response labels/groups must align with topology")
    if not np.all(np.isin(y, [0, 1])) or len(np.unique(y)) != 2:
        raise ValueError("both binary classes are required")
    if not isinstance(n_max, int) or not 1 <= n_max <= 10:
        raise ValueError("n_max must be between 1 and 10")
    if not isinstance(n_folds, int) or n_folds < 2 or len(np.unique(g)) < n_folds:
        raise ValueError("insufficient groups for requested folds")
    c = None if controls is None else _controls(controls, len(z))
    n_max = min(n_max, z.shape[1])
    cv = np.empty((n_folds, n_max))
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(splitter.split(z, y, g)):
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            raise ValueError("each grouped fold needs both classes")
        fold_z = z
        if c is not None:
            residualizer = LinearRegression().fit(c[train], z[train])
            fold_z = z - residualizer.predict(c)
        ranked = _rank(fold_z[train], y[train])
        fit_tokens, eval_tokens = np.isin(index, train), np.isin(index, test)
        counts = np.bincount(index[eval_tokens], minlength=len(z))[test]
        # Candidate head counts are selected using excluded scenarios only.
        for n in range(1, n_max + 1):
            features = np.column_stack([x, fold_z[index][:, ranked[:n]]])
            probe = fit_linear(
                features[fit_tokens], y[index[fit_tokens]], layer=layer, C=C, seed=seed
            )
            scores = probe.token_scores(features[eval_tokens])
            means = np.bincount(index[eval_tokens], weights=scores, minlength=len(z))[test]
            cv[fold, n - 1] = auroc(y[test], means / counts)
        if progress:
            print(f"selection fold {fold + 1}/{n_folds} complete", flush=True)
    mean_cv = cv.mean(axis=0)
    n_selected = int(np.argmax(mean_cv)) + 1
    residualizer = None
    if c is not None:
        residualizer = LinearRegression().fit(c, z)
        z = z - residualizer.predict(c)
    heads = _rank(z, y)[:n_selected]
    if progress:
        print(f"refitting baseline and augmentation with {n_selected} heads", flush=True)
    baseline = fit_linear(x, y[index], layer=layer, C=C, seed=seed)
    augmented = fit_linear(
        np.column_stack([x, z[index][:, heads]]), y[index], layer=layer, C=C, seed=seed
    )
    return AugmentedFit(baseline, augmented, heads, mean_cv, residualizer)


def _controls(controls, n_responses):
    c = np.asarray(controls, dtype=float)
    if c.ndim != 2 or len(c) != n_responses or not np.all(np.isfinite(c)):
        raise ValueError("finite response controls are required for residualization")
    return c


def fit_linear(x, y, *, layer=12, C=1.0, seed=42):
    """Fail on solver nonconvergence rather than silently report an unfinished fit."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return LinearProbe(layer=layer, C=C, seed=seed).fit(x, y)
