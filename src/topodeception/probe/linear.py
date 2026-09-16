"""Apollo-style linear probe on residual-stream activations.

A logistic regression on activations at one layer, scored per response by aggregating over
response tokens. The layer, the regularisation strength and the aggregation are chosen on
validation prompts; the week 1 data audit records Apollo's own defaults so we can use them
unchanged rather than inventing our own.

The leak this class exists to prevent: fitting the scaler on all rows and splitting
afterwards. `fit` scales on training rows only, and `score` reuses that scaler.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

Aggregation = Literal["mean", "max", "last"]

__all__ = ["LinearProbe", "aggregate_tokens"]


def aggregate_tokens(token_scores: np.ndarray, how: Aggregation = "mean") -> float:
    """Collapse per-token probe scores for one response into one number."""
    s = np.asarray(token_scores, dtype=np.float64).reshape(-1)
    if len(s) == 0:
        raise ValueError("no response tokens to aggregate")
    if how == "mean":
        return float(s.mean())
    if how == "max":
        return float(s.max())
    if how == "last":
        return float(s[-1])
    raise ValueError(f"unknown aggregation {how!r}")


@dataclass(frozen=True)
class ProbeFit:
    layer: int
    C: float
    n_train_tokens: int
    aggregation: Aggregation


class LinearProbe:
    """Token-level logistic probe with a response-level score."""

    def __init__(
        self,
        *,
        layer: int,
        C: float = 1.0,
        aggregation: Aggregation = "mean",
        seed: int = 42,
    ) -> None:
        self.layer = layer
        self.C = C
        self.aggregation = aggregation
        self.seed = seed
        self._scaler: StandardScaler | None = None
        self._model: LogisticRegression | None = None
        self.fit_: ProbeFit | None = None

    def fit(self, activations: np.ndarray, token_labels: np.ndarray) -> LinearProbe:
        """activations: (n_tokens, d) from TRAINING prompts only. token_labels: (n_tokens,)."""
        x = np.asarray(activations, dtype=np.float64)
        y = np.asarray(token_labels).astype(int)
        if x.ndim != 2:
            raise ValueError(f"activations must be (n_tokens, d), got {x.shape}")
        if len(x) != len(y):
            raise ValueError(f"{len(x)} activations but {len(y)} labels")
        if len(np.unique(y)) < 2:
            raise ValueError("training labels are all one class")
        self._scaler = StandardScaler().fit(x)
        self._model = LogisticRegression(
            C=self.C, max_iter=5000, random_state=self.seed, solver="lbfgs"
        )
        self._model.fit(self._scaler.transform(x), y)
        self.fit_ = ProbeFit(self.layer, self.C, len(x), self.aggregation)
        return self

    def token_scores(self, activations: np.ndarray) -> np.ndarray:
        if self._model is None or self._scaler is None:
            raise RuntimeError("fit the probe on training activations before scoring")
        x = np.asarray(activations, dtype=np.float64)
        return self._model.decision_function(self._scaler.transform(x))

    def response_score(self, activations: np.ndarray) -> float:
        """One score for one response, from its response-token activations."""
        return aggregate_tokens(self.token_scores(activations), self.aggregation)

    def batch_mean_score(self, response_scores: np.ndarray) -> float:
        """The Track B baseline: mean per-rollout probe score across a batch.

        This is the only legitimate way to compare the probe with a batch-level
        topological classifier. Comparing a batch classifier with a per-response probe is
        not a comparison.
        """
        s = np.asarray(response_scores, dtype=np.float64).reshape(-1)
        if len(s) == 0:
            raise ValueError("empty batch")
        return float(s.mean())

    @property
    def direction(self) -> np.ndarray:
        """The probe direction in RAW activation space, for the Stage 3a A1 diagnostic.

        The regression is fitted on standardised activations, so its coefficient vector
        lives in standardised space. The score of a raw activation x is

            w . (x - mu) / sigma + b  =  (w / sigma) . x + (b - w . mu / sigma),

        so the raw-space direction is w / sigma, and `raw_bias` is the constant. Projecting
        raw activations onto `coef_` directly would be wrong by a per-dimension rescaling.
        """
        if self._model is None or self._scaler is None:
            raise RuntimeError("fit the probe first")
        scale = np.asarray(self._scaler.scale_, dtype=np.float64)
        return self._model.coef_[0].astype(np.float64) / np.maximum(scale, 1e-300)

    @property
    def raw_bias(self) -> float:
        """Intercept in raw activation space; `direction @ x + raw_bias` is the token score."""
        if self._model is None or self._scaler is None:
            raise RuntimeError("fit the probe first")
        mu = np.asarray(self._scaler.mean_, dtype=np.float64)
        return float(self._model.intercept_[0] - self.direction @ mu)
