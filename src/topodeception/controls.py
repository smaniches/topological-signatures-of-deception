"""The controls that run in the same week as the first topological number.

Track A controls: response length, mean attention entropy over the selected heads, and
attention-mass statistics. Track B controls: activation norm and pairwise-distance
summaries. Both tracks also get a controls-only classifier and a residualised score.

Nothing here is optional or post-hoc. Track A is compared with the controls using a paired
prompt-grouped difference and a residualised score. Overlap of marginal AUROC intervals
alone is not interpreted as evidence that the controls explain the Track A signal.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

__all__ = [
    "ControlsOnlyClassifier",
    "activation_norm_features",
    "attention_entropy",
    "attention_mass_on_prompt",
    "residualise",
    "response_length",
]


def response_length(n_tokens: int, n_prompt: int) -> int:
    """The single most likely confound for a statistic that sums |R| edge weights."""
    return int(n_tokens - n_prompt)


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
    totals = rows.sum(axis=-1, keepdims=True)
    rows = rows / np.maximum(totals, 1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(rows > 0, np.log(rows), 0.0)
    ent = -(rows * logs).sum(axis=-1)  # (H, n_response)
    out = ent.mean(axis=1)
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


def activation_norm_features(activations: np.ndarray) -> dict[str, float]:
    """Scale summaries of an activation point cloud, the Track B control battery."""
    a = np.asarray(activations, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"expected (n_points, d), got {a.shape}")
    norms = np.linalg.norm(a, axis=1)
    centred = a - a.mean(axis=0, keepdims=True)
    sq = np.einsum("ij,ij->i", centred, centred)
    return {
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "centroid_norm": float(np.linalg.norm(a.mean(axis=0))),
        "mean_sq_dev": float(sq.mean()),
    }


class ControlsOnlyClassifier:
    """A logistic classifier on the controls alone. The bar Track A has to clear.

    The scaler is fitted inside the training boundary, never on the data it scores.
    """

    def __init__(self, *, seed: int = 42, C: float = 1.0) -> None:
        self.seed = seed
        self.C = C
        self._scaler: StandardScaler | None = None
        self._model: LogisticRegression | None = None

    def fit(self, controls_train: np.ndarray, y_train: np.ndarray) -> ControlsOnlyClassifier:
        x = np.asarray(controls_train, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"controls must be (n_responses, n_controls), got {x.shape}")
        self._scaler = StandardScaler().fit(x)
        self._model = LogisticRegression(
            C=self.C, max_iter=2000, random_state=self.seed, solver="lbfgs"
        )
        self._model.fit(self._scaler.transform(x), np.asarray(y_train).astype(int))
        return self

    def score(self, controls: np.ndarray) -> np.ndarray:
        if self._model is None or self._scaler is None:
            raise RuntimeError("fit on training rows before scoring")
        return self._model.decision_function(
            self._scaler.transform(np.asarray(controls, dtype=np.float64))
        )


def residualise(
    scores_train: np.ndarray,
    controls_train: np.ndarray,
    scores_eval: np.ndarray,
    controls_eval: np.ndarray,
) -> np.ndarray:
    """Remove the part of a monitor's score that the controls linearly explain.

    The regression is fitted on training rows only and applied to evaluation rows, so the
    residualised score is not fitted to the data it is scored on. A monitor that keeps its
    AUROC after this is not just restating response length.
    """
    xs = np.asarray(controls_train, dtype=np.float64)
    xe = np.asarray(controls_eval, dtype=np.float64)
    ys = np.asarray(scores_train, dtype=np.float64).reshape(-1)
    ye = np.asarray(scores_eval, dtype=np.float64).reshape(-1)
    if xs.ndim != 2 or xe.ndim != 2:
        raise ValueError("controls must be 2-d")
    if xs.shape[1] != xe.shape[1]:
        raise ValueError("train and eval controls have different widths")
    model = LinearRegression().fit(xs, ys)
    return ye - model.predict(xe)
