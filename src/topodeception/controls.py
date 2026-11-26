"""Simple-feature baselines predicting deception, fitted on training data only."""

from __future__ import annotations

import warnings

import numpy as np
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

__all__ = [
    "ControlsOnlyClassifier",
    "activation_norm_features",
    "attention_entropy",
    "attention_mass_on_prompt",
]


def response_length(n_tokens: int, n_prompt: int) -> int:
    """The single most likely confound for a statistic that sums |R| edge weights."""
    return int(n_tokens - n_prompt)


def _response_rows(pattern, n_prompt: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The causal response query rows of `pattern` as float64 (H, n_response, n) and their
    sums, on the pattern's own device, so attention computed on a GPU is summarised there.

    A causal softmax row always has mass on its own token, so an empty row means the
    pattern is broken and is rejected rather than averaged in.
    """
    p = torch.as_tensor(pattern)
    p = p[None] if p.ndim == 2 else p
    n = p.shape[-1]
    if not 1 <= n_prompt < n:
        raise ValueError(f"need 1 <= n_prompt < n_tokens, got {n_prompt} and {n}")
    # Row r of the slice is query n_prompt + r, which may attend keys 0..n_prompt + r.
    rows = torch.tril(p[:, n_prompt:, :].to(torch.float64), diagonal=n_prompt)
    totals = rows.sum(dim=-1)
    if not bool((totals > 0).all()):
        raise ValueError("a response attention row has no mass; check the forward pass")
    return rows, totals


def attention_entropy(pattern, n_prompt: int) -> np.ndarray:
    """Mean Shannon entropy of the attention distribution over RESPONSE query rows.

    pattern: (H, n, n) or (n, n), a numpy array or a torch tensor on any device. Returns
    one value per head, in nats. Only the rows for response tokens (queries at index >=
    n_prompt) enter the mean, because the Track A statistic is about how the response
    attaches to the prompt; averaging prompt rows in would let prompt length move a control
    that is meant to track the response. Rows are renormalised over the causal prefix
    before the entropy is taken, so a row that does not sum to one (numerical drift, a
    truncated cache) does not silently deflate it.
    """
    rows, totals = _response_rows(pattern, n_prompt)
    rows = rows / totals[..., None]
    ent = -torch.special.xlogy(rows, rows).sum(dim=-1)  # (H, n_response); 0 log 0 = 0
    return ent.mean(dim=1).cpu().numpy()


def attention_mass_on_prompt(pattern, n_prompt: int) -> np.ndarray:
    """Mean fraction of each response token's attention that lands on the prompt.

    A cheap rival explanation for MTop-Div: a response that attends the prompt heavily has
    short attaching edges regardless of whether it is deceptive.
    """
    rows, totals = _response_rows(pattern, n_prompt)
    return (rows[:, :, :n_prompt].sum(dim=-1) / totals).mean(dim=1).cpu().numpy()


def attention_controls_torch(pattern, n_prompt: int):
    """Float64 equivalents of the SciPy controls, retaining tensors on device.

    Used only by the calibration execution path after parity validation. The
    causal response rows, row renormalization and per-head means are unchanged.
    """
    import torch

    if pattern.ndim != 3 or pattern.shape[-1] != pattern.shape[-2]:
        raise ValueError("attention patterns must be head-by-square matrices")
    if not 1 <= n_prompt < pattern.shape[-1]:
        raise ValueError("invalid response mask")
    rows = torch.tril(pattern.to(torch.float64))[:, n_prompt:, :]
    totals = rows.sum(dim=-1)
    if not bool(torch.isfinite(rows).all()) or bool((rows < 0).any()) or bool((totals <= 0).any()):
        raise ValueError("response attention rows require finite nonnegative positive mass")
    probabilities = rows / totals[..., None]
    entropy_values = torch.special.entr(probabilities).sum(dim=-1).mean(dim=-1)
    mass_values = (rows[:, :, :n_prompt].sum(dim=-1) / totals.clamp_min(1e-300)).mean(dim=-1)
    return entropy_values, mass_values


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
        self._pipeline: Pipeline | None = None

    def fit(self, controls_train: np.ndarray, y_train: np.ndarray) -> ControlsOnlyClassifier:
        x = np.asarray(controls_train, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"controls must be (n_responses, n_controls), got {x.shape}")
        self._pipeline = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=self.C, max_iter=2000, random_state=self.seed, solver="lbfgs"),
        )
        # Fail on nonconvergence, matching fit_linear, rather than report an unfinished fit.
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            self._pipeline.fit(x, np.asarray(y_train))
        return self

    def score(self, controls: np.ndarray) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("fit on training rows before scoring")
        return self._pipeline.decision_function(np.asarray(controls, dtype=np.float64))
