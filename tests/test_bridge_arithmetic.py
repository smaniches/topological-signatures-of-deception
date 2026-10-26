"""Exact tiny-model legacy forward parity and restoration, no downloaded weights."""
import pytest


def test_legacy_bridge_arithmetic_matches_full_forward():
    import copy

    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    from transformer_lens.model_bridge import TransformerBridge
    from transformer_lens.pretrained.weight_conversions.llama import convert_llama_weights
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from topodeception.extraction.weight_processing import bounded_bridge_copy_stages

    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(42)
        c = LlamaConfig(
            hidden_size=512,
            intermediate_size=1024,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=50,
            max_position_embeddings=256,
            rms_norm_eps=1e-6,
        )
        c._attn_implementation = "eager"
        hf = LlamaForCausalLM(c).to(dtype)
        for n, p in hf.named_parameters():
            if "layernorm.weight" in n or "norm.weight" in n:
                p.data.uniform_(0.5, 1.5)
        tok = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
            unk_token="[UNK]",
        )
        lc = HookedTransformerConfig(
            n_layers=2,
            d_model=512,
            n_ctx=256,
            d_head=128,
            n_heads=4,
            n_key_value_heads=2,
            d_mlp=1024,
            d_vocab=50,
            act_fn="silu",
            gated_mlp=True,
            normalization_type="RMS",
            eps=1e-6,
            positional_embedding_type="rotary",
            rotary_dim=128,
            rotary_adjacent_pairs=False,
            original_architecture="LlamaForCausalLM",
            device="cpu",
            dtype=dtype,
        )
        legacy = HookedTransformer(lc)
        with torch.no_grad():
            legacy.load_and_process_state_dict(convert_llama_weights(copy.deepcopy(hf), lc))
        bridge = TransformerBridge.boot_transformers(
            "tiny-llama-test", hf_model=hf, tokenizer=tok, device="cpu", dtype=dtype
        )
        with torch.no_grad(), bounded_bridge_copy_stages():
            bridge.enable_compatibility_mode()
        tokens = torch.arange(132).reshape(1, -1) % 50
        with torch.no_grad():
            la, ca = legacy.run_with_cache(tokens)
            lb, cb = bridge.run_with_cache(tokens)
        stock = lb.clone()
        from topodeception.extraction.bridge_alignment import legacy_bridge_arithmetic

        with (
            torch.no_grad(),
            legacy_bridge_arithmetic(
                bridge, sin=legacy.blocks[0].attn.rotary_sin, cos=legacy.blocks[0].attn.rotary_cos, linear_bias=True
            ) as stats,
        ):
            lb, cb = bridge.run_with_cache(tokens)
        assert stats == {"norm": 5, "rope": 1, "scale": 2, "linear": 9, "mlp_bias_components": 2}
        for key in ca:
            if (
                key in cb
                and (key.startswith("blocks.0.") or key == "hook_embed")
                and ca[key].shape == cb[key].shape
            ):
                assert torch.equal(ca[key], cb[key]), key
        assert torch.equal(la, lb), "logits"
        mask = torch.ones_like(tokens)
        mask[:, 0] = 0
        with pytest.raises(ValueError, match="unpadded"), legacy_bridge_arithmetic(
            bridge, sin=legacy.blocks[0].attn.rotary_sin, cos=legacy.blocks[0].attn.rotary_cos
        ):
            bridge(tokens, attention_mask=mask)
        with pytest.raises(ValueError, match="KV-cached"), legacy_bridge_arithmetic(
            bridge, sin=legacy.blocks[0].attn.rotary_sin, cos=legacy.blocks[0].attn.rotary_cos
        ):
            bridge(tokens, past_key_values=object())
        # Overrides and hooks must restore stock output, including after exceptions.
        with torch.no_grad():
            after = bridge(tokens)
        assert torch.equal(after.logits if hasattr(after, "logits") else after, stock)
