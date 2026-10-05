import numpy as np
import pytest

from topodeception.attacks.projection import probe_direction_diagnostic, project_out_direction


def test_projection_sets_the_component_and_leaves_the_rest():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(40, 12))
    v = rng.normal(size=12)
    unit = v / np.linalg.norm(v)
    out = project_out_direction(a, v, target_projection=0.7)
    np.testing.assert_allclose(out @ unit, np.full(40, 0.7), atol=1e-10)
    # The orthogonal complement is untouched.
    perp = a - np.outer(a @ unit, unit)
    perp_out = out - np.outer(out @ unit, unit)
    np.testing.assert_allclose(perp, perp_out, atol=1e-10)
    assert not np.shares_memory(a, out)

def test_a1_diagnostic_reports_the_gap_it_would_close():
    rng = np.random.default_rng(6)
    v = rng.normal(size=20)
    honest = rng.normal(size=(100, 20))
    deceptive = honest + 3.0 * v / np.linalg.norm(v)
    d = probe_direction_diagnostic(honest, deceptive, v)
    assert d["standardised_gap"] > 2.0
    assert d["a1_target_projection"] == pytest.approx(d["honest_mean_projection"])
