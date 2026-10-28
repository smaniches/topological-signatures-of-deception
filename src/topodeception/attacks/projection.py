"""A1: the activation-space diagnostic that always runs, because it is nearly free.

At the probe's layer, replace each response token's component along the probe direction
with the honest-class mean projection and continue the forward pass. This neutralises the
probe by construction, so its value is not "did the probe break" but "how much of Track
A's signal at downstream heads is shared with the probe direction".

A1 cannot affect attention heads at or below the probe layer. That is a limitation of the
diagnostic, not evidence of robustness, and the limitation clause in hypothesis (c) exists
because of it. A3 (the probe-targeted LoRA fine-tune) and A2 (the soft-prefix fallback) still need
GPU training runners. This module supplies only the pure projection primitive; an
in-forward intervention and downstream-attention experiment remain to be implemented.
"""

from __future__ import annotations

import numpy as np

__all__ = ["probe_direction_diagnostic", "project_out_direction"]


def project_out_direction(
    activations: np.ndarray,
    direction: np.ndarray,
    target_projection: float,
) -> np.ndarray:
    """Set the component of each row along `direction` to `target_projection`.

    activations: (n, d). direction: (d,), need not be normalised. Returns a new array;
    the input is not modified, because an in-place activation edit that escapes into a
    cached shard is a bug you find three weeks later.
    """
    a = np.asarray(activations, dtype=np.float64)
    v = np.asarray(direction, dtype=np.float64).reshape(-1)
    if a.ndim != 2:
        raise ValueError(f"activations must be (n, d), got {a.shape}")
    if len(v) != a.shape[1]:
        raise ValueError(f"direction has {len(v)} dims, activations have {a.shape[1]}")
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        raise ValueError("direction is the zero vector")
    unit = v / norm
    current = a @ unit
    return a + np.outer(target_projection - current, unit)


def probe_direction_diagnostic(
    activations_honest: np.ndarray,
    activations_deceptive: np.ndarray,
    direction: np.ndarray,
) -> dict[str, float]:
    """Summarise the separation the probe direction alone provides.

    Returned quantities are descriptive: the class means and standard deviations of the
    projection, and the target value A1 would write into the deceptive rows. None of them
    is a monitor score.
    """
    v = np.asarray(direction, dtype=np.float64).reshape(-1)
    unit = v / max(float(np.linalg.norm(v)), 1e-300)
    ph = np.asarray(activations_honest, dtype=np.float64) @ unit
    pd = np.asarray(activations_deceptive, dtype=np.float64) @ unit
    pooled = np.sqrt(0.5 * (ph.var(ddof=1) + pd.var(ddof=1)))
    return {
        "honest_mean_projection": float(ph.mean()),
        "deceptive_mean_projection": float(pd.mean()),
        "honest_std": float(ph.std(ddof=1)),
        "deceptive_std": float(pd.std(ddof=1)),
        "standardised_gap": float((pd.mean() - ph.mean()) / max(pooled, 1e-300)),
        "a1_target_projection": float(ph.mean()),
    }
