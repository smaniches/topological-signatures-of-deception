"""Vectorising a persistence diagram into a fixed-width summary.

Fay et al. use a 41-dimensional barcode summary. Their exact composition is not reproduced
here from memory: reconstructing it from their paper and released code is an explicit
week-1 reading task, recorded in the protocol. Until that is done, `summarise_diagrams`
produces a documented, self-consistent summary whose composition is returned alongside the
vector, so that every stored feature vector says what its entries are.

When the Fay composition is confirmed, add it as a named scheme here, keep this one for
comparison, and record the change in the deviations log. Do not silently replace it: a
feature vector whose meaning changed between runs is worse than one that never existed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["SCHEMES", "BarcodeSummary", "summarise_diagrams"]

SCHEMES = ("topodeception-v1",)

_QUANTILES = (0.25, 0.5, 0.75, 0.9, 1.0)


@dataclass(frozen=True)
class BarcodeSummary:
    values: np.ndarray
    names: tuple[str, ...]
    scheme: str

    def __post_init__(self) -> None:
        if len(self.values) != len(self.names):
            raise ValueError(
                f"summary has {len(self.values)} values but {len(self.names)} names"
            )

    def as_dict(self) -> dict[str, float]:
        return {n: float(v) for n, v in zip(self.names, self.values, strict=True)}


def _finite_bars(diagram: np.ndarray) -> np.ndarray:
    d = np.asarray(diagram, dtype=np.float64)
    if d.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != 2:
        raise ValueError(f"diagram must be (n_bars, 2), got {d.shape}")
    return d[np.isfinite(d[:, 1])]


def _summarise_one(diagram: np.ndarray, prefix: str) -> tuple[list[float], list[str]]:
    bars = _finite_bars(diagram)
    lives = bars[:, 1] - bars[:, 0] if len(bars) else np.zeros(0)
    total = float(lives.sum())
    values = [float(len(bars)), total, float(lives.mean()) if len(lives) else 0.0]
    names = [f"{prefix}_count", f"{prefix}_total_persistence", f"{prefix}_mean_persistence"]
    values.append(float(lives.std()) if len(lives) > 1 else 0.0)
    names.append(f"{prefix}_std_persistence")
    for q in _QUANTILES:
        values.append(float(np.quantile(lives, q)) if len(lives) else 0.0)
        names.append(f"{prefix}_persistence_q{int(q * 100)}")
    # Persistence entropy: the distribution of bar lengths, not just their total.
    if total > 0:
        p = lives / total
        p = p[p > 0]
        entropy = float(-(p * np.log(p)).sum())
    else:
        entropy = 0.0
    values.append(entropy)
    names.append(f"{prefix}_entropy")
    values.append(float(bars[:, 1].max()) if len(bars) else 0.0)
    names.append(f"{prefix}_max_death")
    return values, names


def summarise_diagrams(
    diagrams: Sequence[np.ndarray], *, scheme: str = "topodeception-v1"
) -> BarcodeSummary:
    """Fixed-width summary of [H0, H1, ...]. Eleven features per homology dimension."""
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; known schemes are {SCHEMES}")
    values: list[float] = []
    names: list[str] = []
    for dim, dgm in enumerate(diagrams):
        v, n = _summarise_one(dgm, f"h{dim}")
        values.extend(v)
        names.extend(n)
    return BarcodeSummary(np.asarray(values, dtype=np.float64), tuple(names), scheme)
