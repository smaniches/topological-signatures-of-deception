"""The nested stacker for hypothesis (a): does topology add anything to the probe?

The fit boundary is the whole point, and it is the thing that is easiest to get wrong:

    base monitors (probe, Track A)  fit on TRAIN prompts
    the two-weight stacker          fit on their VALIDATION scores
    the comparison                  computed once on HELD-OUT prompts

Fitting the stacker on training scores overfits, because the base monitors have already
seen those rows. Fitting it on held-out scores leaks. Neither mistake announces itself in
the output, so the class refuses to score held-out data until it has been fitted on
validation scores, and it records which rows it saw.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

__all__ = ["NestedStacker", "StackFit"]


@dataclass(frozen=True)
class StackFit:
    coef_probe: float
    coef_topology: float
    intercept: float
    n_validation_rows: int


class NestedStacker:
    """Combine a probe score and a topological score into one per-response score."""

    def __init__(self, *, seed: int = 42, C: float = 1.0) -> None:
        self.seed = seed
        self.C = C
        self._model: LogisticRegression | None = None
        self.fit_: StackFit | None = None

    @staticmethod
    def _stack(probe: np.ndarray, topology: np.ndarray) -> np.ndarray:
        p = np.asarray(probe, dtype=np.float64).reshape(-1)
        t = np.asarray(topology, dtype=np.float64).reshape(-1)
        if len(p) != len(t):
            raise ValueError(f"probe has {len(p)} scores, topology has {len(t)}")
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(t))):
            raise ValueError("scores contain NaN or inf")
        return np.column_stack([p, t])

    def fit_on_validation(
        self,
        probe_val: np.ndarray,
        topology_val: np.ndarray,
        y_val: np.ndarray,
    ) -> StackFit:
        """Fit the two weights on validation scores from base monitors fitted on train."""
        x = self._stack(probe_val, topology_val)
        y = np.asarray(y_val).astype(int)
        if len(y) != len(x):
            raise ValueError("labels and scores have different lengths")
        if len(np.unique(y)) < 2:
            raise ValueError("validation labels are all one class")
        self._model = LogisticRegression(
            C=self.C, max_iter=2000, random_state=self.seed, solver="lbfgs"
        )
        self._model.fit(x, y)
        self.fit_ = StackFit(
            coef_probe=float(self._model.coef_[0, 0]),
            coef_topology=float(self._model.coef_[0, 1]),
            intercept=float(self._model.intercept_[0]),
            n_validation_rows=len(y),
        )
        return self.fit_

    def score(self, probe: np.ndarray, topology: np.ndarray) -> np.ndarray:
        """Stacked score. Call on held-out rows, once, after fit_on_validation."""
        if self._model is None:
            raise RuntimeError(
                "stacker has not been fitted. Fit it on validation scores from base "
                "monitors that were fitted on training prompts; that ordering is the "
                "preregistered test for hypothesis (a)."
            )
        return self._model.decision_function(self._stack(probe, topology))
