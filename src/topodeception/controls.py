"""Simple-feature baselines predicting deception, fitted on training data only."""

from __future__ import annotations

import numpy as np
from scipy.stats import entropy
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

__all__ = [
    "ControlsOnlyClassifier",
    "attention_entropy",
    "attention_mass_on_prompt",
]


def attention_entropy(pattern: np.ndarray, n_prompt: int) -> np.ndarray:
    """Mean Shannon entropy of the attention distribution over RESPONSE query rows.

    pattern: (H, n, n) or (n, n). Returns one value per head, in nats. Only the rows for
    response tokens (queries at index >= n_prompt) enter the mean, because the Track A
    statistic is about how the response attaches to the prompt; averaging prompt rows in
    would let prompt length move a control that is meant to track the response. Rows are
    renormalised over the causal prefix before the entropy is taken, so a row that does not
    sum to one (numerical drift, a truncated cache) does not silently deflate it.
    """
    p = np.asarray(pattern, dtype=np.float64)
    single = p.ndim == 2
    if single:
        p = p[None]
    n = p.shape[-1]
    if not 1 <= n_prompt < n:
        raise ValueError(f"need 1 <= n_prompt < n_tokens, got {n_prompt} and {n}")
    rows = np.tril(p)[:, n_prompt:, :]
    if not np.isfinite(rows).all() or np.any(rows < 0) or np.any(rows.sum(axis=-1) <= 0):
        raise ValueError("response attention rows require finite nonnegative positive mass")
    out = entropy(rows, axis=-1).mean(axis=1)
    return out[0:1] if single else out


def attention_mass_on_prompt(pattern: np.ndarray, n_prompt: int) -> np.ndarray:
    """Mean fraction of each response token's attention that lands on the prompt.

    A cheap rival explanation for MTop-Div: a response that attends the prompt heavily has
    short attaching edges regardless of whether it is deceptive.
    """
    p = np.asarray(pattern, dtype=np.float64)
    single = p.ndim == 2
    if single:
        p = p[None]
    resp = np.tril(p)[:, n_prompt:, :]
    totals = resp.sum(axis=-1)
    on_prompt = resp[:, :, :n_prompt].sum(axis=-1)
    frac = on_prompt / np.maximum(totals, 1e-300)
    out = frac.mean(axis=1)
    return out[0:1] if single else out


class ControlsOnlyClassifier:
    """A logistic classifier on the controls alone. The bar Track A has to clear.

    The scaler is fitted inside the training boundary, never on the data it scores.
    """

    def __init__(self, *, seed: int = 42, C: float = 1.0) -> None:
        self.seed = seed
        self.C = C
        self._pipeline: Pipeline | None = None

    def fit(self, controls_train: np.ndarray, y_train: np.ndarray) -> ControlsOnlyClassifier:
        x = np.asarray(controls_train, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"controls must be (n_responses, n_controls), got {x.shape}")
        self._pipeline = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=self.C, max_iter=2000, random_state=self.seed, solver="lbfgs"),
        )
        self._pipeline.fit(x, np.asarray(y_train))
        return self

    def score(self, controls: np.ndarray) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("fit on training rows before scoring")
        return self._pipeline.decision_function(np.asarray(controls, dtype=np.float64))
