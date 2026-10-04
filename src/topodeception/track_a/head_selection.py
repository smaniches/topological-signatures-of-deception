"""Head selection, TOHA-faithful.

TOHA selects heads on a small labelled sample and scores a response by the mean divergence
over the selected heads. There is no learned weighting and no forward feature search:

1.  Normalise: d_ij = MTopDiv_ij / |R| for response i and head j, so that a long response
    does not look "more divergent" than a short one by virtue of summing more edges.
2.  Rank heads by class-mean separation on the selection sample,
        Delta_j = mean_{i deceptive} d_ij - mean_{i honest} d_ij.
3.  For N = 1 .. N_max, the score of a response is the mean of d_ij over the top-N heads.
    Choose the N whose score has the highest AUROC on the validation prompts.

By default every TRAINING response is used, following the Week 2 slides. An explicit
50-100 response subsample remains available for reproducing earlier exploratory runs. Validation prompts are used for exactly one thing,
choosing N. Held-out prompts are not accepted by this class at all.

Two diagnostics ship with the selector, because a signal carried by heads that change from
seed to seed is not a signal we understand: `jaccard` (overlap of head sets across seeds)
and `SelectionResult.gap` (selection-sample minus validation AUROC).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..evaluation.metrics import auroc

__all__ = ["SelectionResult", "TOHAHeadSelector", "jaccard", "normalise_divergences"]

SELECTION_SAMPLE_RANGE = (50, 100)


def jaccard(a: Sequence[int], b: Sequence[int]) -> float:
    """Overlap of two selected head sets. 1.0 means identical, 0.0 means disjoint."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def normalise_divergences(divergences: np.ndarray, n_response: np.ndarray) -> np.ndarray:
    """d_ij = MTopDiv_ij / |R_i|. Both inputs are validated; the result is float64."""
    d = np.asarray(divergences, dtype=np.float64)
    r = np.asarray(n_response, dtype=np.float64).reshape(-1)
    if d.ndim != 2:
        raise ValueError(f"divergences must be (n_responses, n_heads), got {d.shape}")
    if len(r) != len(d):
        raise ValueError(f"{len(d)} responses but {len(r)} response lengths")
    if np.any(r < 1):
        raise ValueError("every response must have at least one token")
    if not np.all(np.isfinite(d)):
        raise ValueError("divergences contain NaN or inf")
    return d / r[:, None]


@dataclass
class SelectionResult:
    heads: list[int]  # top-N heads, in rank order
    delta: np.ndarray  # class-mean separation for every head, on the selection sample
    n_selected: int
    validation_auroc: float
    selection_auroc: float
    auroc_by_n: list[float] = field(default_factory=list)
    selection_rows: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    @property
    def gap(self) -> float:
        """Selection-sample minus validation AUROC. Large and positive means fitted."""
        return self.selection_auroc - self.validation_auroc


class TOHAHeadSelector:
    """Mean-separation ranking on a small training sample; N chosen on validation."""

    def __init__(
        self,
        *,
        n_max: int = 10,
        selection_sample: int | None = None,
        seed: int = 42,
    ) -> None:
        lo, hi = SELECTION_SAMPLE_RANGE
        if n_max < 1:
            raise ValueError(f"n_max must be at least 1, got {n_max}")
        if selection_sample is not None and not lo <= selection_sample <= hi:
            raise ValueError(
                f"selection_sample must be between {lo} and {hi} (protocol: order 50 to "
                f"100 labelled examples), got {selection_sample}"
            )
        self.n_max = n_max
        self.selection_sample = selection_sample
        self.seed = seed
        self.result_: SelectionResult | None = None

    @staticmethod
    def _labels(y: np.ndarray, name: str) -> np.ndarray:
        y = np.asarray(y).astype(int)
        bad = set(np.unique(y).tolist()) - {0, 1}
        if bad:
            raise ValueError(f"{name} labels must be 0/1, found {sorted(bad)}")
        if len(np.unique(y)) < 2:
            raise ValueError(f"{name} labels are all one class")
        return y

    def _draw_selection_sample(self, y_train: np.ndarray) -> np.ndarray:
        """Row indices of the selection sample, both classes guaranteed present."""
        n = len(y_train)
        if self.selection_sample is None:
            return np.arange(n)
        if n < self.selection_sample:
            raise ValueError(
                f"training set has {n} responses but the selection sample needs "
                f"{self.selection_sample}; the protocol range is {SELECTION_SAMPLE_RANGE}"
            )
        rng = np.random.default_rng(self.seed)
        for _ in range(100):
            rows = np.sort(rng.choice(n, size=self.selection_sample, replace=False))
            if len(np.unique(y_train[rows])) == 2:
                return rows
        raise RuntimeError("could not draw a selection sample containing both classes")

    def fit(
        self,
        div_train: np.ndarray,
        y_train: np.ndarray,
        n_response_train: np.ndarray,
        div_val: np.ndarray,
        y_val: np.ndarray,
        n_response_val: np.ndarray,
    ) -> SelectionResult:
        """Rank on a sample of the training rows; choose N on the validation rows."""
        d_tr = normalise_divergences(div_train, n_response_train)
        d_va = normalise_divergences(div_val, n_response_val)
        if d_tr.shape[1] != d_va.shape[1]:
            raise ValueError(
                f"head count differs between train ({d_tr.shape[1]}) and validation "
                f"({d_va.shape[1]}); they must index the same heads"
            )
        y_tr = self._labels(y_train, "train")
        y_va = self._labels(y_val, "validation")
        if len(y_tr) != len(d_tr) or len(y_va) != len(d_va):
            raise ValueError("divergences and labels have different lengths")

        rows = self._draw_selection_sample(y_tr)
        d_sel, y_sel = d_tr[rows], y_tr[rows]
        delta = d_sel[y_sel == 1].mean(axis=0) - d_sel[y_sel == 0].mean(axis=0)
        ranked = np.argsort(-delta, kind="stable")  # deterministic under ties
        n_cap = min(self.n_max, d_tr.shape[1])

        auroc_by_n: list[float] = []
        for n in range(1, n_cap + 1):
            top = ranked[:n]
            auroc_by_n.append(auroc(y_va, d_va[:, top].mean(axis=1)))
        # Loop over N, which is a small parameter grid, not over samples.
        best_n = int(np.argmax(auroc_by_n)) + 1
        heads = ranked[:best_n].tolist()

        self.result_ = SelectionResult(
            heads=heads,
            delta=delta,
            n_selected=best_n,
            validation_auroc=float(auroc_by_n[best_n - 1]),
            selection_auroc=float(auroc(y_sel, d_sel[:, heads].mean(axis=1))),
            auroc_by_n=[float(a) for a in auroc_by_n],
            selection_rows=rows,
        )
        return self.result_

    def score(self, divergences: np.ndarray, n_response: np.ndarray) -> np.ndarray:
        """Per-response score: mean normalised divergence over the selected heads."""
        if self.result_ is None:
            raise RuntimeError("fit the selector on training and validation rows first")
        d = normalise_divergences(divergences, n_response)
        return d[:, self.result_.heads].mean(axis=1)
