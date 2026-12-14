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


@pytest.mark.parametrize("kv_heads", [None, 1])
def test_lora_real_forward_backward_update_and_projection(kv_heads):
    import torch
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    from topodeception.attacks.runtime import install_lora, projection_hook, response_loss

    torch.manual_seed(42)
    model = HookedTransformer(HookedTransformerConfig(n_layers=2, d_model=16, n_ctx=16,
        d_head=8, n_heads=2, n_key_value_heads=kv_heads, d_mlp=32, d_vocab=20, act_fn='relu', device='cpu'))
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    original = model(tokens).detach()
    params = install_lora(model, rank=2, alpha=4)
    torch.testing.assert_close(model(tokens), original)
    optimizer = torch.optim.AdamW(params, lr=0.01)
    loss, ce, score = response_loss(model, tokens, 2, 5, np.ones(16), 0., 0, True, 0.1)
    assert all(torch.isfinite(v) for v in (loss, ce, score))
    control_loss, control_ce, _ = response_loss(model, tokens, 2, 5, np.ones(16), 0., 0, True, 0.0)
    torch.testing.assert_close(control_loss, control_ce)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    optimizer.step()
    assert not torch.equal(model(tokens), original)
    value = torch.randn(1, 5, 16)
    changed = projection_hook(np.ones(16), 0.7, 2, 5)(value, None)
    torch.testing.assert_close(changed[:, :2], value[:, :2])
    torch.testing.assert_close(changed[:, 2:] @ (torch.ones(16) / 4), torch.full((1, 3), .7))


def test_removing_adapters_restores_exact_base_for_matched_control():
    import torch
    from torch.nn.utils import parametrize
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    from topodeception.attacks.runtime import install_lora

    torch.manual_seed(7)
    model = HookedTransformer(HookedTransformerConfig(n_layers=1, d_model=8, n_ctx=8,
        d_head=4, n_heads=2, n_key_value_heads=1, d_mlp=16, d_vocab=10, act_fn='relu', device='cpu'))
    tokens = torch.tensor([[1, 2, 3]])
    original = model(tokens).detach().clone()
    params = install_lora(model, 2, 4)
    with torch.no_grad():
        for parameter in params:
            parameter.add_(0.5)
    assert not torch.equal(model(tokens), original)
    for name in ('W_Q', '_W_V'):
        parametrize.remove_parametrizations(model.blocks[0].attn, name, leave_parametrized=False)
    torch.testing.assert_close(model(tokens), original, rtol=0, atol=0)


def test_a1_all_head_forward_preserves_preintervention_attention():
    import torch
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    from topodeception.attacks.runtime import extract_projected_attention
    from topodeception.extraction.hooks import TrackAExtractor

    torch.manual_seed(12)
    model = HookedTransformer(HookedTransformerConfig(n_layers=3, d_model=16, n_ctx=16,
        d_head=8, n_heads=2, n_key_value_heads=1, d_mlp=32, d_vocab=20, act_fn='relu', device='cpu'))
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    baseline = TrackAExtractor(n_prompt=2, n_tokens=5, n_layers=3)
    def record(pattern, hook):
        baseline.add_layer(hook.layer(), pattern[0].detach().numpy())
        return pattern
    with torch.inference_mode():
        model.run_with_hooks(tokens, fwd_hooks=[(lambda n: n.endswith('attn.hook_pattern'), record)], return_type=None)
    original = baseline.finish()
    projected = extract_projected_attention(model, tokens, 2, 5, np.ones(16), 10., 0)
    assert len(projected.divergences) == 6
    np.testing.assert_array_equal(projected.divergences[:2], original.divergences[:2])
    assert np.any(projected.divergences[2:] != original.divergences[2:])
    assert np.isfinite(projected.divergences).all()
    assert np.isfinite(projected.entropy).all()


def test_adapter_disk_roundtrip_and_config_provenance(tmp_path):
    import json

    import torch
    from torch.nn.utils import parametrize
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    from topodeception.attacks.runtime import install_lora, load_adapter
    from topodeception.provenance import sha256_file

    torch.manual_seed(3)
    model = HookedTransformer(HookedTransformerConfig(n_layers=1, d_model=8, n_ctx=8,
        d_head=4, n_heads=2, n_key_value_heads=1, d_mlp=16, d_vocab=10, act_fn='relu', device='cpu'))
    cfg = dict(rank=2, alpha=4, steps=64, model='fixture', revision='a' * 40)
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(cfg))
    params = install_lora(model, cfg['rank'], cfg['alpha'])
    tokens = torch.tensor([[1, 2, 3]])
    optimizer = torch.optim.AdamW(params, lr=.01)
    model(tokens).square().mean().backward()
    optimizer.step()
    expected = model(tokens).detach().clone()
    adapter = tmp_path / 'adapter.npz'
    np.savez_compressed(adapter, **{name: p.detach().float().numpy() for name, p in model.named_parameters() if p.requires_grad})
    status = dict(complete=True, smoke=False, steps=64, seed=42, condition='attack',
        config_sha256=sha256_file(config_path), runtime=dict(model='fixture',
        resolved_model_commit='a' * 40, resolved_tokenizer_commit='a' * 40))
    status_path = tmp_path / 'status.json'
    status_path.write_text(json.dumps(status))
    for name in ('W_Q', '_W_V'):
        parametrize.remove_parametrizations(model.blocks[0].attn, name, leave_parametrized=False)
    load_adapter(model, adapter, cfg, config_path=config_path)
    torch.testing.assert_close(model(tokens), expected, rtol=0, atol=0)
    for name in ('W_Q', '_W_V'):
        parametrize.remove_parametrizations(model.blocks[0].attn, name, leave_parametrized=False)
    # Alpha changes scaling without changing array shapes; old loading silently accepted it.
    changed = cfg | dict(alpha=8)
    config_path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='configuration'):
        load_adapter(model, adapter, changed, config_path=config_path)
    assert not parametrize.is_parametrized(model.blocks[0].attn)
    config_path.write_text(json.dumps(cfg))
    status['runtime']['resolved_model_commit'] = 'b' * 40
    status_path.write_text(json.dumps(status))
    with pytest.raises(ValueError, match='model/tokenizer'):
        load_adapter(model, adapter, cfg, config_path=config_path)
    assert not parametrize.is_parametrized(model.blocks[0].attn)
