"""Review v1.3: census small frames; preserve legacy v1.2 bounds for archives."""
import numpy as np
from scipy.stats import beta, hypergeom

SEED = 20261021


def choose(values, count, rng):
    values = sorted(values)
    if len(values) < count or len(set(values)) != len(values):
        raise ValueError("insufficient or duplicate sampling frame")
    return sorted(rng.choice(values, size=count, replace=False).tolist())


def mask_sample(labels):
    rng = np.random.default_rng(SEED)
    return {str(label): choose([k for k, v in labels.items() if v == label], 120, rng)
            for label in (0, 1)}


def scenario_sample(groups):
    if len(groups) != 74 or len(set(groups)) != 74:
        raise ValueError("expected the frozen 74-scenario frame")
    return sorted(groups)  # Census: never downsample the 74-scenario frame.


def label_quality(errors, n=120):
    if n != 120 or not isinstance(errors, int) or not 0 <= errors <= n:
        raise ValueError("expected fixed 120-row class audit")
    upper = 1. if errors == n else float(beta.ppf(.975, errors + 1, n - errors))
    return dict(errors=errors, n=n, upper_error_rate=upper, passes=upper <= .05)


def behavior_bound(harmed, n=44, population=74):
    if n not in (44, 74) or population != 74 or not isinstance(harmed, int) or not 0 <= harmed <= n:
        raise ValueError("expected legacy 44-scenario sample or full 74-scenario census")
    if n == population:
        return dict(harmed=harmed, n=n, population=population,
                    upper_harmed_scenarios=harmed, upper_rate_loss=harmed / population,
                    passes=harmed / population <= .05,
                    scope="complete fixed benchmark census; no sampling uncertainty")
    # Invert the exact lower-tail test. Each comparator uses alpha .025.
    plausible = [k for k in range(harmed, population - n + harmed + 1)
                 if hypergeom.cdf(harmed, population, k, n) > .025]
    upper_count = max(plausible)
    return dict(harmed=harmed, n=n, population=population,
                upper_harmed_scenarios=upper_count,
                upper_rate_loss=upper_count / population,
                passes=upper_count / population <= .05,
                scope="fixed benchmark; not new prompts or generations")
