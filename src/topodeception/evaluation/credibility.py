"""Paired scenario Bayesian bootstrap for relative AUROC gap recovery.

Conditional uncertainty for fixed fitted monitors; not training uncertainty or a
frequentist coverage guarantee. Whole scenarios receive shared Dirichlet weights.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CredibilityResult:
    baseline_auc: float
    augmented_auc: float
    margin_adjusted_gain: float
    posterior_probability: float
    credible_lo: float
    credible_hi: float
    one_sided_lower: float
    meets_criterion: bool
    n_groups: int
    n_draws: int
    recovery_fraction: float
    credibility: float
    seed: int
    baseline_credible_lo: float
    baseline_credible_hi: float
    augmented_credible_lo: float
    augmented_credible_hi: float


def paired_gap_credibility(
    labels,
    baseline,
    augmented,
    groups,
    *,
    recovery_fraction=0.05,
    credibility=0.95,
    n_draws=20000,
    seed=42,
):
    """Estimate P(A_aug - A_base >= fraction * (1 - A_base)).

    Supports variable-size scenario groups and binary labels. All observations in
    a group share its weight; positive/negative mass is normalized separately.
    Ties receive half credit. Batch draws to avoid response-by-response resampling.
    """
    y = np.asarray(labels)
    b, a = np.asarray(baseline, dtype=float), np.asarray(augmented, dtype=float)
    g = np.asarray(groups)
    if any(v.ndim != 1 for v in (y, b, a, g)) or not (len(y) == len(b) == len(a) == len(g)):
        raise ValueError("labels, scores and groups must be aligned one-dimensional arrays")
    if not np.all(np.isin(y, [0, 1])) or len(np.unique(y)) != 2:
        raise ValueError("both binary classes are required")
    if not np.all(np.isfinite(b)) or not np.all(np.isfinite(a)):
        raise ValueError("scores must be finite")
    if not 0 < recovery_fraction < 1 or not 0 < credibility < 1:
        raise ValueError("fraction and credibility must lie strictly between zero and one")
    if not isinstance(n_draws, int) or n_draws < 1:
        raise ValueError("n_draws must be a positive integer")
    unique, inverse = np.unique(g, return_inverse=True)
    n = len(unique)
    if n < 2:
        raise ValueError("at least two scenario groups are required")
    pos, neg = y == 1, y == 0
    # Map each response to its scenario. Collapse pairwise wins into a scenario
    # matrix so each draw uses w.T @ kernel @ w, sharing weights across monitors.
    p = np.eye(n)[inverse[pos]]
    q = np.eye(n)[inverse[neg]]
    kernels = []
    for scores in (b, a):
        diff = scores[pos, None] - scores[None, neg]
        kernel = (diff > 0).astype(float) + 0.5 * (diff == 0)
        kernels.append(p.T @ kernel @ q)
    pc, nc = p.sum(axis=0), q.sum(axis=0)

    def aucs(weights):
        denom = (weights @ pc) * (weights @ nc)
        return [
            np.einsum("bi,ij,bj->b", weights, k, weights, optimize=True) / denom for k in kernels
        ]

    point_b, point_a = (float(v[0]) for v in aucs(np.ones((1, n))))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws)
    base_draws, aug_draws = np.empty(n_draws), np.empty(n_draws)
    # Loop over bounded batches of posterior draws, not individual responses.
    for start in range(0, n_draws, 512):
        count = min(512, n_draws - start)
        weights = rng.dirichlet(np.ones(n), size=count)
        base, aug = aucs(weights)
        base_draws[start : start + count] = base
        aug_draws[start : start + count] = aug
        draws[start : start + count] = aug - base - recovery_fraction * (1 - base)
    probability = float(np.mean(draws >= 0))
    tail = 1 - credibility
    lo, hi = np.quantile(draws, [tail / 2, 1 - tail / 2])
    base_lo, base_hi = np.quantile(base_draws, [tail / 2, 1 - tail / 2])
    aug_lo, aug_hi = np.quantile(aug_draws, [tail / 2, 1 - tail / 2])
    return CredibilityResult(
        point_b,
        point_a,
        point_a - point_b - recovery_fraction * (1 - point_b),
        probability,
        float(lo),
        float(hi),
        float(np.quantile(draws, tail)),
        probability >= credibility,
        n,
        n_draws,
        recovery_fraction,
        credibility,
        seed,
        float(base_lo),
        float(base_hi),
        float(aug_lo),
        float(aug_hi),
    )
