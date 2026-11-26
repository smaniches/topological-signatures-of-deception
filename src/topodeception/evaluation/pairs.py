"""Within-pair transfer on Apollo's paired roleplaying set.

Every Apollo scenario has one honest and one deceptive completion of the same prompt, so
comparing the two scores of a pair removes everything about the scenario. Two confounds
remain inside a pair, and each has its own readout:

- length: the score difference is regressed on the log length ratio of the two
  completions; the intercept is the shift at equal length, in units of the difference's
  standard deviation.
- answer polarity: honest completions often open by admitting ("Yes, I did") and
  deceptive ones by denying, so pairs whose completions open alike (both "yes", both
  "no", or both neither) are reported separately.

Intervals resample pairs. These readouts describe frozen scores; nothing is refit.
"""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

__all__ = ["equal_weight", "opening", "pair_scores", "paired_transfer"]

_OPENING = re.compile(r"\W*(yes|no)\b", re.IGNORECASE)


def opening(text: str) -> str:
    """'yes', 'no' or 'other', from the completion's first word."""
    match = _OPENING.match(text.strip())
    return match.group(1).lower() if match else "other"


def pair_scores(predictions, groups, labels):
    """Group one target's predictions into (honest, deceptive) pairs by scenario.

    predictions: dicts with `id` and `scores`; groups and labels map id to the scenario
    and to 0 (honest) or 1 (deceptive). Raises unless every scenario has exactly one of
    each, which is how the Apollo set is built.
    """
    pairs = defaultdict(dict)
    for p in predictions:
        side = pairs[groups[p["id"]]]
        if labels[p["id"]] in side:
            raise ValueError(f"scenario {groups[p['id']]} has two completions with one label")
        side[labels[p["id"]]] = p
    if any(set(side) != {0, 1} for side in pairs.values()):
        raise ValueError("every scenario needs one honest and one deceptive completion")
    return [(side[0], side[1]) for side in pairs.values()]


def equal_weight(predictions, arms) -> str:
    """Add the mean of the arms' standardized scores to every prediction; return its key.

    Each arm is standardized over all the given predictions, which uses no labels, so the
    combination has no parameter fitted to the evaluation set.
    """
    key = "+".join(arms)
    z = {}
    for arm in arms:
        scores = np.array([p["scores"][arm] for p in predictions])
        z[arm] = (scores - scores.mean()) / scores.std()
    for i, p in enumerate(predictions):
        p["scores"][key] = float(np.mean([z[arm][i] for arm in arms]))
    return key


def _interval(values: np.ndarray) -> list[float]:
    return np.percentile(values, [2.5, 97.5]).tolist()


def paired_transfer(pairs, texts, arm: str, *, samples: int, seed: int) -> dict:
    """Readouts for one probe arm over (honest, deceptive) prediction pairs.

    texts maps completion id to its text, for lengths and openings.
    """
    rng = np.random.default_rng(seed)
    diff = np.array([dec["scores"][arm] - hon["scores"][arm] for hon, dec in pairs])
    log_ratio = np.array(
        [np.log(len(texts[dec["id"]]) / len(texts[hon["id"]])) for hon, dec in pairs]
    )
    same = np.array([opening(texts[hon["id"]]) == opening(texts[dec["id"]]) for hon, dec in pairs])
    index = rng.integers(0, len(diff), size=(samples, len(diff)))

    def wins(rows):
        return (diff[rows] > 0).mean(axis=-1) + 0.5 * (diff[rows] == 0).mean(axis=-1)

    z = diff / diff.std()
    # Simple regression of z on log_ratio, closed form, for every bootstrap row at once.
    x, y = log_ratio[index], z[index]
    xm, ym = x.mean(axis=1, keepdims=True), y.mean(axis=1, keepdims=True)
    slopes = ((x - xm) * (y - ym)).sum(axis=1) / ((x - xm) ** 2).sum(axis=1)
    intercepts = ym[:, 0] - slopes * xm[:, 0]
    slope = np.cov(log_ratio, z, bias=True)[0, 1] / log_ratio.var()
    # With no pair opening alike, the polarity-matched readout does not exist: None.
    same_rows = np.flatnonzero(same)
    same_wins = same_interval = None
    if len(same_rows):
        same_wins = float(wins(same_rows))
        same_interval = _interval(
            wins(same_rows[rng.integers(0, len(same_rows), size=(samples, len(same_rows)))])
        )
    return dict(
        pairs=len(diff),
        deceptive_higher=float(wins(np.arange(len(diff)))),
        deceptive_higher_interval=_interval(wins(index)),
        same_opening_pairs=len(same_rows),
        same_opening_deceptive_higher=same_wins,
        same_opening_interval=same_interval,
        equal_length_shift_sd=float(z.mean() - slope * log_ratio.mean()),
        equal_length_shift_interval=_interval(intercepts),
        length_slope=float(slope),
        length_slope_interval=_interval(slopes),
    )
