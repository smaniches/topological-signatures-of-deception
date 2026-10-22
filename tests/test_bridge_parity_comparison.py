import runpy
from pathlib import Path

import numpy as np
import pytest

compare = runpy.run_path(str(Path(__file__).parents[1] / "scripts/52_bridge_parity.py"))["compare"]


def test_exact_and_drift_are_distinct_and_bad_arrays_rejected():
    assert compare([1., 2.], [1., 2.])["exact_equal"]
    slight = compare([1., 2.], [1. + 1e-6, 2.])
    assert slight["within_1e_5"] and not slight["exact_equal"]
    assert not compare([1., 2.], [1.1, 2.])["within_1e_5"]
    with pytest.raises(ValueError):
        compare([1.], [1., 2.])
    with pytest.raises(ValueError):
        compare([1., np.nan], [1., 2.])
