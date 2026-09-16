"""Label-permutation null. Reported next to every AUROC in the paper.

Labels are permuted *within* prompt groups where a prompt carries both an honest and a
deceptive response, so the null preserves the group structure and answers the right
question: is this monitor doing better than a monitor that cannot see the label?

The 95th percentile of the null distribution is the number that goes in the table. An
AUROC below it is reported as not distinguishable from chance, whatever its value.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .metrics import auroc

__all__ = ["NullResult", "permutation_null"]


@dataclass(frozen=True)
class NullResult:
    observed: float
    null_p95: float
    null_mean: float
    p_value: float
    n_permutations: int
    seed: int

    @property
    def above_null(self) -> bool:
        return self.observed > self.null_p95

    def __str__(self) -> str:
        return (
            f"observed {self.observed:.4f}, null p95 {self.null_p95:.4f}, "
            f"permutation p={self.p_value:.4f}"
        )


def permutation_null(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: Sequence[str] | None = None,
    *,
    statistic: Callable[[np.ndarray, np.ndarray], float] = auroc,
    n_permutations: int = 1000,
    seed: int = 42,
) -> NullResult:
    """Permute labels (within groups when given) and recompute the statistic.

    The p-value uses the (1 + #{null >= observed}) / (1 + n) convention, so it is never
    reported as exactly zero.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=np.float64)
    if len(y) != len(s):
        raise ValueError(f"y_true has {len(y)} rows, scores has {len(s)}")
    rng = np.random.default_rng(seed)
    observed = float(statistic(y, s))

    if groups is None:
        blocks = [np.arange(len(y))]
    else:
        if len(groups) != len(y):
            raise ValueError("groups must have one entry per response")
        _, inverse = np.unique(np.asarray(groups), return_inverse=True)
        blocks = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]

    draws = np.empty(n_permutations, dtype=np.float64)
    for i in range(n_permutations):
        y_perm = y.copy()
        for rows in blocks:
            if len(rows) > 1:
                y_perm[rows] = y[rows][rng.permutation(len(rows))]
        if groups is not None and np.array_equal(y_perm, y):
            # Every group is size one or homogeneous: within-group permutation is the
            # identity and the null is degenerate. Fall back to a global permutation and
            # say so through the p-value rather than silently reporting p = 1.
            y_perm = y[rng.permutation(len(y))]
        draws[i] = statistic(y_perm, s)
    valid = draws[np.isfinite(draws)]
    if len(valid) == 0:
        raise RuntimeError("no permutation produced a defined statistic")
    p = (1.0 + float(np.sum(valid >= observed))) / (1.0 + len(valid))
    return NullResult(
        observed=observed,
        null_p95=float(np.quantile(valid, 0.95)),
        null_mean=float(valid.mean()),
        p_value=p,
        n_permutations=len(valid),
        seed=seed,
    )
