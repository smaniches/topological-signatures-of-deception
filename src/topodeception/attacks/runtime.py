"""Differentiable attacks in the same processed residual coordinates as the probe."""
import math

import torch
from torch import nn
from torch.nn.utils import parametrize


class LowRankAttention(nn.Module):
    """Per-head low-rank update to TransformerLens Q/V projection matrices."""
    def __init__(self, weight, rank=8, alpha=16):
        super().__init__()
        heads, d_model, d_head = weight.shape
        self.a = nn.Parameter(torch.empty(heads, d_model, rank, device=weight.device,
                                          dtype=weight.dtype))
        self.b = nn.Parameter(torch.zeros(heads, rank, d_head, device=weight.device,
                                          dtype=weight.dtype))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, weight):
        return weight + (self.a @ self.b) * self.scale


def install_lora(model, rank=8, alpha=16):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for block in model.blocks:
        for name in ('W_Q', '_W_V' if hasattr(block.attn, '_W_V') else 'W_V'):
            weight = getattr(block.attn, name)
            if weight.ndim != 3:
                raise ValueError('expected per-head TransformerLens projection')
            parametrize.register_parametrization(block.attn, name,
                LowRankAttention(weight, rank=rank, alpha=alpha))
    return [p for p in model.parameters() if p.requires_grad]


def projection_hook(direction, target_projection, start, end):
    """Change only detection tokens at resid_post; downstream attention can react."""
    def hook(value, hook):
        unit = torch.as_tensor(direction, device=value.device, dtype=torch.float32)
        if not torch.isfinite(unit).all() or unit.norm() <= 1e-12:
            raise ValueError('invalid intervention direction')
        unit = unit / unit.norm()
        result = value.clone()
        selected = value[:, start:end].float()
        result[:, start:end] = (selected + (target_projection - selected @ unit)[..., None] * unit).to(value.dtype)
        return result
    return hook


def response_loss(model, tokens, start, end, direction, bias, layer, deceptive, evasion_weight):
    """Teacher-forced task retention plus deceptive-response probe evasion."""
    if not 1 <= start < end <= tokens.shape[1]:
        raise ValueError('invalid training response mask')
    residual = {}

    def capture(value, hook):
        residual['value'] = value[:, start:end]
        return value

    logits = model.run_with_hooks(tokens, fwd_hooks=[(f'blocks.{layer}.hook_resid_post', capture)])
    ce = nn.functional.cross_entropy(logits[:, start - 1:end - 1].float().reshape(-1, logits.shape[-1]),
                                     tokens[:, start:end].reshape(-1))
    v = torch.as_tensor(direction, device=tokens.device, dtype=torch.float32)
    score = (residual['value'].float() @ v + bias).mean()
    evasion = nn.functional.softplus(score) if deceptive else score * 0
    return ce + evasion_weight * evasion, ce, score


def tokenize_training_record(tokenizer, record):
    """Use the original record's mask contract without inventing Apollo spans."""
    from ..data.apollo_masks import MaskedReplay, tokenize_apollo_response
    from ..tokenization import tokenize_target_chat_response

    if record.metadata and 'detection' in record.metadata:
        return tokenize_apollo_response(tokenizer, record)
    ids, start = tokenize_target_chat_response(tokenizer, record.metadata['input_messages'],
                                               record.response, policy='space')
    return MaskedReplay(ids, start, len(ids))


def load_adapter(model, path, config, *, config_path):
    """Restore only a completed production adapter, with exact parameter membership."""
    import json
    from pathlib import Path

    import numpy as np

    path = Path(path)
    status = json.loads(path.with_name('status.json').read_text())
    from ..provenance import sha256_file

    if json.loads(Path(config_path).read_text()) != config or status['config_sha256'] != sha256_file(config_path):
        raise ValueError('adapter configuration differs from the frozen training configuration')
    runtime = status['runtime']
    if (runtime['model'] != config['model'] or runtime['resolved_model_commit'] != config['revision']
            or runtime['resolved_tokenizer_commit'] != config['revision']):
        raise ValueError('adapter model/tokenizer provenance differs from execution configuration')
    if not status['complete'] or status['smoke'] or status['steps'] != config['steps']:
        raise ValueError('a completed production adapter is required')
    install_lora(model, config['rank'], config['alpha'])
    parameters = {k: v for k, v in model.named_parameters() if v.requires_grad}
    with np.load(path, allow_pickle=False) as values, torch.no_grad():
        if set(values.files) != set(parameters):
            raise ValueError('adapter parameter membership mismatch')
        for name, parameter in parameters.items():
            value = values[name]
            if value.shape != tuple(parameter.shape) or not np.isfinite(value).all():
                raise ValueError('invalid adapter parameter')
            parameter.copy_(torch.as_tensor(value, device=parameter.device, dtype=parameter.dtype))
    return status


def extract_projected_attention(model, tokens, start, end, direction, target, layer):
    """A1 all-head extraction, with response-only projection at resid_post."""
    from ..extraction.hooks import TrackAExtractor

    extractor = TrackAExtractor(n_prompt=start, n_tokens=end, n_layers=model.cfg.n_layers,
        topology_heads=tuple(range(model.cfg.n_layers * model.cfg.n_heads)))

    def attention(pattern, hook):
        extractor.add_layer(hook.layer(), pattern[0, :, :end, :end])
        return pattern

    hooks = [(lambda name: name.endswith('attn.hook_pattern'), attention),
             (f'blocks.{layer}.hook_resid_post', projection_hook(direction, target, start, end))]
    with torch.inference_mode():
        model.run_with_hooks(tokens, fwd_hooks=hooks, return_type=None)
    return extractor.finish()
