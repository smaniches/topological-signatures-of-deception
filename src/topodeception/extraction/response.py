"""Capture residuals and attention summaries in a single teacher-forced pass."""

import numpy as np

from .hooks import TrackAExtractor


def capture_response(model, tokens, n_prompt, layers):
    import torch

    extractor = TrackAExtractor(n_prompt=n_prompt, n_tokens=tokens.shape[1])
    names = {f"blocks.{i}.hook_resid_post": i for i in layers}
    cache = {}

    def attention(pattern, hook):
        extractor.add_layer(hook.layer(), pattern[0].detach().float().cpu().numpy())
        return pattern

    def residual(value, hook):
        cache[f"layer_{names[hook.name]}"] = (
            value[0, n_prompt:].detach().float().cpu().numpy().astype(np.float32)
        )
        return value

    with torch.inference_mode():
        model.run_with_hooks(
            tokens,
            fwd_hooks=[
                (lambda name: name.endswith("attn.hook_pattern"), attention),
                (lambda name: name in names, residual),
            ],
            return_type=None,
        )
    if len(cache) != len(layers):
        raise ValueError("requested residual hooks did not all fire")
    return cache, extractor.finish()
