"""Prompt-grouped bootstrap. Intervals are over prompts, never over responses.

One prompt contributes an honest and a deceptive response. Resampling responses would
treat those as independent and give an interval that is too narrow. Resampling prompts,
carrying all of their responses along, is the interval the protocol reports.

Differences between monitors are computed on the *same* resamples (paired), which is why
`paired_bootstrap_diff` takes both score vectors at once rather than being called twice.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .metrics import auroc

__all__ = [
    "BootstrapResult",
    "bootstrap_draws",
    "interval",
    "paired_bootstrap_diff",
    "prompt_grouped_bootstrap",
]


@dataclass(frozen=True)
class BootstrapResult:
    point: float
    lo: float
    hi: float
    n_resamples: int
    n_valid: int
    alpha: float
    seed: int

    def __str__(self) -> str:
        return f"{self.point:.4f} [{self.lo:.4f}, {self.hi:.4f}]"

    @property
    def excludes_zero(self) -> bool:
        return self.lo > 0.0 or self.hi < 0.0


def _group_index(groups: Sequence[str]) -> tuple[np.ndarray, list[np.ndarray]]:
    uniq, inverse = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    return uniq, members


def _resample_rows(members: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    picks = rng.integers(0, len(members), size=len(members))
    return np.concatenate([members[p] for p in picks])


def bootstrap_draws(
    y_true: np.ndarray,
    scores: dict[str, np.ndarray],
    groups: Sequence[str],
    *,
    statistic: Callable[[np.ndarray, np.ndarray], float] = auroc,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """`statistic` of every named score vector, on the full sample and on the same prompt
    resamples: (name -> point, name -> draws).

    The resamples are those `prompt_grouped_bootstrap` and `paired_bootstrap_diff` make
    for this seed, so `interval` of one vector's draws, or of the difference of two,
    reproduces those functions while each vector is scored once per resample however
    many comparisons it enters.
    """
    y = np.asarray(y_true).astype(int)
    arrays = {name: np.asarray(s, dtype=np.float64) for name, s in scores.items()}
    if len(groups) != len(y) or any(len(s) != len(y) for s in arrays.values()):
        raise ValueError("y_true, every score vector and groups must have the same length")
    _, members = _group_index(groups)
    if len(members) < 2:
        raise ValueError("bootstrap over prompts needs at least two distinct prompts")
    rng = np.random.default_rng(seed)
    points = {name: float(statistic(y, s)) for name, s in arrays.items()}
    draws = {name: np.empty(n_resamples, dtype=np.float64) for name in arrays}
    for i in range(n_resamples):
        rows = _resample_rows(members, rng)
        for name, s in arrays.items():
            draws[name][i] = statistic(y[rows], s[rows])
    return points, draws


def interval(
    point: float, draws: np.ndarray, *, alpha: float = 0.05, seed: int = 42
) -> BootstrapResult:
    """Percentile interval of bootstrap draws. Undefined draws are dropped and counted
    in `n_valid`; with fewer than half defined there is no interval to report."""
    valid = draws[np.isfinite(draws)]
    if len(valid) < 0.5 * len(draws):
        raise RuntimeError(f"only {len(valid)}/{len(draws)} resamples were valid")
    lo, hi = np.quantile(valid, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(point, float(lo), float(hi), len(draws), len(valid), alpha, seed)


def prompt_grouped_bootstrap(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: Sequence[str],
    *,
    statistic: Callable[[np.ndarray, np.ndarray], float] = auroc,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapResult:
    """Percentile interval for `statistic`, resampling whole prompts with replacement.

    Resamples in which the statistic is undefined (one class absent) are dropped and
    counted in `n_valid`; if many are dropped the interval is not trustworthy and the
    count is there so that you can see it.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=np.float64)
    if not (len(y) == len(s) == len(groups)):
        raise ValueError(f"lengths differ: y={len(y)}, scores={len(s)}, groups={len(groups)}")
    _, members = _group_index(groups)
    if len(members) < 2:
        raise ValueError("bootstrap over prompts needs at least two distinct prompts")
    rng = np.random.default_rng(seed)
    point = float(statistic(y, s))
    draws = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        rows = _resample_rows(members, rng)
        draws[b] = statistic(y[rows], s[rows])
    valid = draws[np.isfinite(draws)]
    if len(valid) < 0.5 * n_resamples:
        raise RuntimeError(
            f"only {len(valid)}/{n_resamples} resamples produced a defined statistic; "
            "the sample is too small or too imbalanced for a prompt-grouped bootstrap"
        )
    lo, hi = np.quantile(valid, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(point, float(lo), float(hi), n_resamples, len(valid), alpha, seed)


def paired_bootstrap_diff(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    groups: Sequence[str],
    *,
    statistic: Callable[[np.ndarray, np.ndarray], float] = auroc,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapResult:
    """Interval for statistic(a) - statistic(b) on identical resamples.

    This is the function every "monitor A beats monitor B by X" claim in the report must
    go through. `result.excludes_zero` is the preregistered condition; the margin itself
    is compared against the locked value in the protocol.
    """
    y = np.asarray(y_true).astype(int)
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if not (len(y) == len(a) == len(b) == len(groups)):
        raise ValueError("y_true, both score vectors and groups must have the same length")
    _, members = _group_index(groups)
    if len(members) < 2:
        raise ValueError("bootstrap over prompts needs at least two distinct prompts")
    rng = np.random.default_rng(seed)
    point = float(statistic(y, a)) - float(statistic(y, b))
    draws = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        rows = _resample_rows(members, rng)
        draws[i] = statistic(y[rows], a[rows]) - statistic(y[rows], b[rows])
    valid = draws[np.isfinite(draws)]
    if len(valid) < 0.5 * n_resamples:
        raise RuntimeError(f"only {len(valid)}/{n_resamples} resamples were valid")
    lo, hi = np.quantile(valid, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(point, float(lo), float(hi), n_resamples, len(valid), alpha, seed)
