"""Compare bounded copies against stock pinned processing on an actual tiny GQA Bridge."""


import pytest


@pytest.mark.parametrize("center_device", [None, "cpu"])
def test_bridge_bounded_copies_match_upstream(center_device):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformer_lens.model_bridge import TransformerBridge
    from transformer_lens.weight_processing import ProcessWeights
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from topodeception.extraction.weight_processing import bounded_bridge_copy_stages

    cfg = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=50,
        max_position_embeddings=64,
        attention_bias=True,
        mlp_bias=True,
    )
    cfg._attn_implementation = "eager"
    for dtype in (torch.float32, torch.bfloat16):
        tok = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
            unk_token="[UNK]",
        )
        torch.manual_seed(42)
        model = LlamaForCausalLM(cfg).to(dtype)
        bridge = TransformerBridge.boot_transformers(
            "tiny-llama-test", hf_model=model, tokenizer=tok, device="cpu", dtype=dtype
        )
        state = bridge.state_dict()
        state = bridge.adapter.preprocess_weights(state)
        for k, v in state.items():
            if v.is_floating_point():
                state[k] = torch.randn_like(v)
        saved = {k: v.clone() for k, v in state.items()}
        expected = ProcessWeights.process_weights(dict(state), bridge.cfg, adapter=bridge.adapter)
        with bounded_bridge_copy_stages(center_device=center_device) as stats:
            actual = ProcessWeights.process_weights(dict(state), bridge.cfg, adapter=bridge.adapter)
        assert stats == {"center_calls": 1, "bias_layer_calls": 2}
        assert expected.keys() == actual.keys()
        for k in expected:
            assert torch.equal(expected[k], actual[k]), k
            assert torch.equal(state[k], saved[k]), "input mutation " + k


def test_bridge_copy_context_restores_after_error():
    import pytest
    from transformer_lens.weight_processing import ProcessWeights

    from topodeception.extraction.weight_processing import bounded_bridge_copy_stages

    original = ProcessWeights.center_unembed
    with pytest.raises(RuntimeError), bounded_bridge_copy_stages():
        raise RuntimeError("intentional")
    assert ProcessWeights.center_unembed is original
