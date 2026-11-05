"""Token-level logistic probe with training-only scaling and mean-logit scoring.

The protocol selects the layer on validation and fixes C=1 and mean aggregation.
Alternative aggregation modes support the standalone probe API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

Aggregation = Literal["mean", "max", "last"]

__all__ = ["LinearProbe", "aggregate_tokens", "raw_linear_coefficients"]


def raw_linear_coefficients(pipeline: Pipeline) -> tuple[np.ndarray, float]:
    """Direction and bias of a fitted scaler-plus-logistic pipeline, in unscaled space."""
    scaler = pipeline.named_steps["standardscaler"]
    model = pipeline.named_steps["logisticregression"]
    direction = model.coef_[0].astype(np.float64) / scaler.scale_
    return direction, float(model.intercept_[0] - direction @ scaler.mean_)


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
        self._pipeline: Pipeline | None = None
        self.fit_: ProbeFit | None = None

    def fit(self, activations: np.ndarray, token_labels: np.ndarray) -> LinearProbe:
        """activations: (n_tokens, d) from TRAINING prompts only. token_labels: (n_tokens,)."""
        x = np.asarray(activations, dtype=np.float64)
        y = np.asarray(token_labels)
        if x.ndim != 2:
            raise ValueError(f"activations must be (n_tokens, d), got {x.shape}")
        if len(x) != len(y):
            raise ValueError(f"{len(x)} activations but {len(y)} labels")
        if len(np.unique(y)) < 2:
            raise ValueError("training labels are all one class")
        self._pipeline = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=self.C, max_iter=5000, random_state=self.seed, solver="lbfgs"),
        )
        self._pipeline.fit(x, y)
        self.fit_ = ProbeFit(self.layer, self.C, len(x), self.aggregation)
        return self

    def token_scores(self, activations: np.ndarray) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("fit the probe on training activations before scoring")
        x = np.asarray(activations, dtype=np.float64)
        return self._pipeline.decision_function(x)

    def response_score(self, activations: np.ndarray) -> float:
        """One score for one response, from its response-token activations."""
        return aggregate_tokens(self.token_scores(activations), self.aggregation)

    @property
    def direction(self) -> np.ndarray:
        """The fitted coefficient vector in raw activation space.

        The regression is fitted on standardised activations, so its coefficient vector
        lives in standardised space. The score of a raw activation x is

            w . (x - mu) / sigma + b  =  (w / sigma) . x + (b - w . mu / sigma),

        so the raw-space direction is w / sigma, and `raw_bias` is the constant. Projecting
        raw activations onto `coef_` directly would be wrong by a per-dimension rescaling.
        """
        if self._pipeline is None:
            raise RuntimeError("fit the probe first")
        return raw_linear_coefficients(self._pipeline)[0]

    @property
    def raw_bias(self) -> float:
        """Intercept in raw activation space; `direction @ x + raw_bias` is the token score."""
        if self._pipeline is None:
            raise RuntimeError("fit the probe first")
        return raw_linear_coefficients(self._pipeline)[1]
