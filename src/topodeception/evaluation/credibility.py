"""Paired scenario Bayesian bootstrap for relative AUROC gap recovery.

Conditional uncertainty for fixed fitted monitors; not training uncertainty or a
frequentist coverage guarantee. Whole scenarios receive shared Dirichlet weights.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from .shift import auc_draws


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
    Scikit-learn computes the point AUROCs; auc_draws computes each batch of weighted
    draws, including ties, and is tested against scikit-learn. The custom logic assigns
    one Dirichlet weight per scenario and applies the recovery criterion.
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
    point_b, point_a = float(roc_auc_score(y, b)), float(roc_auc_score(y, a))
    rng = np.random.default_rng(seed)
    base_draws, aug_draws = np.empty(n_draws), np.empty(n_draws)
    labels_int = y.astype(int)
    # Bound the weight allocation; the batch size also fixes the seeded draw sequence.
    for start in range(0, n_draws, 512):
        count = min(512, n_draws - start)
        weights = rng.dirichlet(np.ones(n), size=count)[:, inverse]
        base_draws[start : start + count] = auc_draws(labels_int, b, weights)
        aug_draws[start : start + count] = auc_draws(labels_int, a, weights)
    draws = aug_draws - base_draws - recovery_fraction * (1 - base_draws)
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
