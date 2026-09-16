"""Activation point clouds and their persistence. Gated behind Track A.

The unit is a batch: one point is the last-token residual-stream activation of one rollout
at a fixed layer, and one batch of k rollouts believed to share a provenance is one point
cloud, one diagram, one row of the batch classifier.

Euclidean Vietoris-Rips is primary, because the method is Fay et al.'s and that is what
they did. Two things ship alongside it rather than instead of it:

    `intrinsic_dimension_twonn`  reported for every cloud. Euclidean VR persistence
                                 degenerates when the intrinsic dimension approaches the
                                 ambient dimension (Damrich, Berens, Kobak, NeurIPS 2024);
                                 knowing where we sit is the difference between a result
                                 and an artefact.
    `subsample_stability`        the diagram is recomputed on a second random subsample of
                                 the same batch; a summary that moves is not interpreted.

The spectral-distance variant is the controlled ablation and is a week-9 task, not a
week-1 one; it goes here when Track B is unblocked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "StabilityReport",
    "intrinsic_dimension_twonn",
    "subsample_stability",
    "vietoris_rips_diagrams",
]


def vietoris_rips_diagrams(
    points: np.ndarray,
    *,
    maxdim: int = 1,
    metric: str = "euclidean",
) -> list[np.ndarray]:
    """Persistence diagrams of a point cloud. Returns [H0, H1, ...] as (n_bars, 2) arrays.

    `metric` is passed through to ripser and recorded by the caller in the run manifest,
    because the metric is an experimental factor here, not a default.
    """
    from ripser import ripser

    x = np.asarray(points, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"points must be (n_points, d), got {x.shape}")
    if len(x) < 3:
        raise ValueError(f"need at least 3 points for a meaningful diagram, got {len(x)}")
    if not np.all(np.isfinite(x)):
        raise ValueError("point cloud contains NaN or inf")
    return ripser(x, maxdim=maxdim, metric=metric)["dgms"]


def intrinsic_dimension_twonn(points: np.ndarray, *, discard_fraction: float = 0.1) -> float:
    """Two-nearest-neighbour intrinsic dimension estimate (Facco et al., 2017).

    Reported for every cloud. Compare it with the ambient dimension: as the ratio
    approaches one, Euclidean VR persistence on raw activations stops carrying the
    structure it appears to carry.
    """
    x = np.asarray(points, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"points must be (n_points, d), got {x.shape}")
    n = len(x)
    if n < 10:
        raise ValueError(f"TwoNN needs at least 10 points, got {n}")
    # Squared-distance expansion, clipped at zero before the square root: floating point
    # produces small negatives for pairs that should be at distance zero, and sqrt of a
    # negative is a NaN that propagates silently.
    sq = np.einsum("ij,ij->i", x, x)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)
    np.fill_diagonal(d2, np.inf)
    d = np.sqrt(np.maximum(d2, 0.0))
    nearest = np.sort(d, axis=1)[:, :2]
    r1, r2 = nearest[:, 0], nearest[:, 1]
    keep = r1 > 0
    if keep.sum() < 10:
        raise ValueError("too many duplicate points for a TwoNN estimate")
    mu = np.sort(r2[keep] / r1[keep])
    m = len(mu)
    # The empirical CDF is computed over the FULL sample and only then truncated. Computing
    # it over the truncated sample stretches F back towards 1 and inflates the estimate by
    # roughly 50% on a low-dimensional manifold, which is exactly the regime this estimate
    # exists to detect.
    f = np.arange(1, m + 1, dtype=np.float64) / (m + 1.0)
    k = int(m * (1.0 - discard_fraction))
    mu, f = mu[:k], f[:k]
    # Slope through the origin of log(mu) against -log(1 - F), the maximum-likelihood
    # estimate of Facco et al.
    xs = np.log(mu)
    ys = -np.log1p(-f)
    return float(np.dot(xs, ys) / max(np.dot(xs, xs), 1e-300))


@dataclass(frozen=True)
class StabilityReport:
    relative_change: float
    threshold: float

    @property
    def stable(self) -> bool:
        return self.relative_change <= self.threshold

    def __str__(self) -> str:
        verdict = "stable" if self.stable else "UNSTABLE"
        return f"{verdict}: relative change {self.relative_change:.3f} (threshold {self.threshold})"


def subsample_stability(
    points: np.ndarray,
    summarise,
    *,
    fraction: float = 0.5,
    threshold: float = 0.05,
    seed: int = 42,
    maxdim: int = 1,
) -> StabilityReport:
    """Recompute the summary on two disjoint random halves and compare.

    `summarise` maps a list of diagrams to a 1-d feature vector. A summary whose relative
    change exceeds `threshold` is not interpreted: the batch is too small for the diagram
    to be about the population rather than about the draw.
    """
    x = np.asarray(points, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    k = int(len(x) * fraction)
    if k < 3:
        raise ValueError(f"subsample of {k} points is too small")
    a = np.asarray(summarise(vietoris_rips_diagrams(x[idx[:k]], maxdim=maxdim)), dtype=np.float64)
    b = np.asarray(summarise(vietoris_rips_diagrams(x[idx[k : 2 * k]], maxdim=maxdim)), dtype=np.float64)
    denom = max(float(np.linalg.norm(a) + np.linalg.norm(b)) / 2.0, 1e-300)
    return StabilityReport(float(np.linalg.norm(a - b) / denom), threshold)
