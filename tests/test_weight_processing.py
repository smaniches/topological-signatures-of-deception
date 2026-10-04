"""Numerical parity with upstream processing, including GQA and nonzero biases."""
import pytest


def test_bounded_llama_processing_matches_upstream_and_restores_patch():
    torch = pytest.importorskip('torch')
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    from transformer_lens.weight_processing import ProcessWeights

    from topodeception.extraction.weight_processing import bounded_llama_weight_processing

    torch.manual_seed(42)
    for dtype in (torch.bfloat16, torch.float32):
        cfg = HookedTransformerConfig(
            n_layers=2, d_model=32, n_ctx=64, d_head=8, n_heads=4,
            n_key_value_heads=2, d_mlp=64, d_vocab=50, act_fn='silu',
            gated_mlp=True, normalization_type='RMS',
            positional_embedding_type='rotary', original_architecture='LlamaForCausalLM',
            device='cpu', dtype=dtype,
        )
        source = HookedTransformer(cfg).state_dict()
        # Exercise real folding rather than identity norms / zero biases.
        for k, v in source.items():
            if v.is_floating_point():
                source[k] = torch.randn_like(v)
        preserved = {k: v.clone() for k, v in source.items()}
        expected = ProcessWeights.process_weights(dict(source), cfg)
        original = ProcessWeights.fold_layer_norm
        with bounded_llama_weight_processing():
            actual = ProcessWeights.process_weights(dict(source), cfg)
        assert ProcessWeights.fold_layer_norm is original
        assert actual.keys() == expected.keys()
        for k in expected:
            assert actual[k].dtype == expected[k].dtype
            assert torch.equal(actual[k], expected[k]), k
            assert torch.equal(source[k], preserved[k]), f'input changed: {k}'


def test_bounded_processing_restores_functions_after_failure():
    pytest.importorskip('transformer_lens')
    from transformer_lens.weight_processing import ProcessWeights

    from topodeception.extraction.weight_processing import bounded_llama_weight_processing

    original = ProcessWeights.center_unembed
    with pytest.raises(RuntimeError, match='intentional'), bounded_llama_weight_processing():
        raise RuntimeError('intentional')
    assert ProcessWeights.center_unembed is original
