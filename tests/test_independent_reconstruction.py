"""Hand-computed expectations do not call the production monitor scorer."""
import runpy
from pathlib import Path

import numpy as np
import pytest

reconstruct = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/44_reconstruct_liars.py")
)["reconstruct"]


def test_five_monitors_dense_sparse_and_invalid_window():
    x = np.array([[1., 2.], [3., 4.]])
    primary = dict(baseline_direction=np.array([2., -1.]), baseline_bias=1.,
                   augmented_direction=np.array([2., -1., 3.]), augmented_bias=1.,
                   selected_heads=np.array([1]))
    diagnostics = dict(track_a_heads=np.array([0, 1]),
        controls_direction=np.array([1., 2., 3.]), controls_bias=-1.,
        probe_controls_direction=np.array([2., -1., 1., 2., 3.]), probe_controls_bias=0.)
    row = dict(meta=np.array([5, 3, 1]), divergences=np.array([4., 8.]),
               entropy=np.array([.5, .5]), prompt_mass=np.array([.25, .25]))
    expected = dict(probe=2., probe_plus_topology=14., track_a=3.,
                    controls_only=2.75, probe_plus_controls=4.75)
    assert reconstruct(x, row, primary, diagnostics) == pytest.approx(expected)
    # Nontrivial sparse storage order must map by global head ID.
    sparse = dict(row, divergences=np.array([8., 4.]))
    assert reconstruct(x, sparse, primary, diagnostics, [1, 0]) == pytest.approx(expected)
    with pytest.raises(ValueError, match="window mismatch"):
        reconstruct(x[:1], row, primary, diagnostics)
