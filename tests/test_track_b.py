import numpy as np
import pytest

from topodeception.track_b.barcode import summarise_diagrams
from topodeception.track_b.pointcloud import (
    intrinsic_dimension_twonn,
    subsample_stability,
    vietoris_rips_diagrams,
)


def test_intrinsic_dimension_recovers_a_plane_in_high_dimensions():
    """Points on a 2-d plane embedded in 50-d must estimate near 2, not near 50."""
    rng = np.random.default_rng(7)
    latent = rng.normal(size=(600, 2))
    basis = rng.normal(size=(2, 50))
    assert intrinsic_dimension_twonn(latent @ basis) == pytest.approx(2.0, abs=0.4)

def test_intrinsic_dimension_of_isotropic_noise_is_large():
    rng = np.random.default_rng(8)
    assert intrinsic_dimension_twonn(rng.normal(size=(600, 10))) > 6.0

def test_barcode_summary_is_fixed_width_and_named():
    rng = np.random.default_rng(9)
    dgms = vietoris_rips_diagrams(rng.normal(size=(60, 4)), maxdim=1)
    s = summarise_diagrams(dgms)
    assert len(s.values) == len(s.names) == 22  # 11 features per homology dimension
    assert np.all(np.isfinite(s.values))
    assert s.names[0] == "h0_count"
    assert set(s.as_dict()) == set(s.names)

def test_barcode_summary_rejects_an_unknown_scheme():
    with pytest.raises(ValueError, match="unknown scheme"):
        summarise_diagrams([np.zeros((0, 2))], scheme="fay-41d")

def test_subsample_stability_is_stable_on_a_clean_circle():
    rng = np.random.default_rng(10)
    theta = rng.uniform(0, 2 * np.pi, 300)
    circle = np.c_[np.cos(theta), np.sin(theta)]
    report = subsample_stability(
        circle, lambda d: summarise_diagrams(d).values, threshold=0.25, maxdim=1, seed=1
    )
    assert report.stable, str(report)
