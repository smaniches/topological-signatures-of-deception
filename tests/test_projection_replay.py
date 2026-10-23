import numpy as np
import pytest

from topodeception.attacks.projection_replay import differences


def test_difference_report_rejects_nonfinite_and_does_not_tolerate_drift():
    a = np.array([1., 2.], dtype=np.float32)
    b = a.copy()
    b[0] = np.nextafter(b[0], np.float32(2.))
    result = differences(a, b)
    assert not result['exact_equal']
    assert result['different_elements'] == 1
    assert result['max_abs'] > 0
    with pytest.raises(ValueError, match='nonfinite'):
        differences(a, [1., np.nan])
    with pytest.raises(ValueError, match='shapes'):
        differences(a, [1.])


def test_real_gqa_replay_separates_saved_drift_from_intervention():
    import torch
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    from topodeception.attacks.projection_replay import (
        compare_projection_replay,
        extract_unmodified_attention,
    )

    torch.manual_seed(12)
    model = HookedTransformer(HookedTransformerConfig(n_layers=3, d_model=16, n_ctx=16,
        d_head=8, n_heads=2, n_key_value_heads=1, d_mlp=32, d_vocab=20,
        act_fn='relu', device='cpu'))
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    saved = extract_unmodified_attention(model, tokens, 2, 5)
    # Deliberate corruption of saved features must remain visible, not be forgiven.
    saved[0] += 0.125
    report = compare_projection_replay(model, tokens, 2, 5, np.ones(16), 10., 0, saved)
    assert report['same_device_unaffected']['exact_equal']
    assert report['same_device_repeat']['exact_equal']
    assert not report['saved_vs_original']['exact_equal']
    assert not report['saved_vs_projected_unaffected']['exact_equal']
    assert report['saved_vs_original']['different_elements'] == 1
    assert report['downstream']['different_elements'] > 0
