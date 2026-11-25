"""Frozen-monitor distribution shift: independent datasets, paired monitors."""

import numpy as np
from sklearn.metrics import roc_auc_score


def auc_draws(labels, scores, weights):
    """Weighted AUROC, including ties; one row per posterior weight draw."""
    y = np.asarray(labels)
    score = np.asarray(scores, dtype=float)
    order = np.argsort(score, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    pos = np.add.reduceat(weights[:, order] * y[order], starts, axis=1)
    neg = np.add.reduceat(weights[:, order] * (1 - y[order]), starts, axis=1)
    return (pos * (np.cumsum(neg, axis=1) - neg / 2)).sum(axis=1) / (
        pos.sum(axis=1) * neg.sum(axis=1)
    )


def dataset_draws(data, rng, n_draws):
    y = np.asarray(data["labels"])
    groups = np.asarray(data["groups"])
    if y.ndim != 1 or groups.shape != y.shape or set(y) != {0, 1}:
        raise ValueError("aligned groups and both binary classes required")
    if len(set(data["response_ids"])) != len(y):
        raise ValueError("response IDs must be unique and aligned")
    unique, inverse = np.unique(groups, return_inverse=True)
    if len(unique) < 2:
        raise ValueError("at least two groups required")
    arrays = {k: np.asarray(v, dtype=float) for k, v in data["scores"].items()}
    if any(v.shape != y.shape or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("finite aligned scores required")
    draws = {k: np.empty(n_draws) for k in arrays}
    for start in range(0, n_draws, 128):
        count = min(128, n_draws - start)
        weights = rng.dirichlet(np.ones(len(unique)), size=count)[:, inverse]
        for k, values in arrays.items():
            draws[k][start:start + count] = auc_draws(y, values, weights)
    points = {k: float(roc_auc_score(y, v)) for k, v in arrays.items()}
    return points, draws


def shift_report(id_data, ood_data, *, seed=42, n_draws=20000, credibility=0.95):
    if not isinstance(n_draws, int) or n_draws < 1 or not 0 < credibility < 1:
        raise ValueError("invalid posterior configuration")
    if set(id_data["scores"]) != set(ood_data["scores"]) or not {
        "probe", "track_a", "probe_plus_topology"
    }.issubset(id_data["scores"]):
        raise ValueError("matching frozen monitors required")
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    p_id, d_id = dataset_draws(id_data, rngs[0], n_draws)
    p_ood, d_ood = dataset_draws(ood_data, rngs[1], n_draws)
    tail = (1 - credibility) / 2

    def interval(values):
        return list(map(float, np.quantile(values, [tail, 1 - tail])))

    delta = {k: d_ood[k] - d_id[k] for k in d_id}
    contrast = delta["track_a"] - delta["probe"]
    probability = float(np.mean(contrast > 0))
    augmentation = d_ood["probe_plus_topology"] - d_ood["probe"] - 0.05 * (1 - d_ood["probe"])

    def separation_change(ood, in_distribution):
        return np.abs(ood - 0.5) - np.abs(in_distribution - 0.5)

    separation = (separation_change(d_ood["track_a"], d_id["track_a"])
                  - separation_change(d_ood["probe"], d_id["probe"]))
    return {
        "seed": seed, "n_draws": n_draws, "credibility": credibility,
        "uncertainty": "conditional on fixed monitors; independent group weights between datasets, shared across monitors within dataset",
        "monitors": {k: {
            "stage1_auc": p_id[k], "stage2_auc": p_ood[k],
            "stage2_interval": interval(d_ood[k]),
            "change": p_ood[k] - p_id[k], "change_interval": interval(delta[k]),
        } for k in d_id},
        "test_b": {"contrast": (p_ood["track_a"] - p_id["track_a"]) - (p_ood["probe"] - p_id["probe"]),
                   "interval": interval(contrast), "probability_positive": probability,
                   "meets_criterion": probability >= credibility},
        "secondary_augmentation": {"margin_interval": interval(augmentation),
                                   "probability": float(np.mean(augmentation >= 0))},
        # Not a protocol test and never a substitute for test_b. test_b uses frozen score
        # direction, so a reversal counts as loss; this shows direction-free ranking change.
        "diagnostic_direction_free_separation": {
            "contrast": float(separation_change(p_ood["track_a"], p_id["track_a"])
                              - separation_change(p_ood["probe"], p_id["probe"])),
            "interval": interval(separation),
            "probability_positive": float(np.mean(separation > 0)),
        },
    }
