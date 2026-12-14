"""Capture residuals and attention summaries in a single teacher-forced pass."""

import os
from pathlib import Path

import numpy as np

from .hooks import TrackAExtractor

CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")


def container_cpu_count() -> int:
    """CPUs this process may actually use.

    Container hosts expose every core (128 on the RunPod RTX PRO 6000 hosts) while the
    cgroup quota allows far fewer (about 14). Torch sizes its thread pool from the visible
    cores, and oversubscribing the quota made per-layer topology 2-3x slower on the pod.
    Without a cgroup v2 quota file, or with quota "max", every visible core is usable.
    """
    if not CGROUP_CPU_MAX.exists():
        return os.cpu_count()
    quota, period = CGROUP_CPU_MAX.read_text().split()
    if quota == "max":
        return os.cpu_count()
    return max(1, int(quota) // int(period))


def capture_response(model, tokens, n_prompt, layers):
    """Residuals for `layers` and per-head attention summaries for every layer.

    Attention patterns are summarised on the GPU that computed them. On an idle RTX PRO
    6000, one 64-head layer took 0.06 s at 800 response tokens and 0.31 s at 2,050,
    about 9x faster than 32 CPU threads, with identical results. (An earlier
    measurement favoured the CPU because a generation job shared the GPU.) The caller
    still sizes torch's CPU thread pool with `container_cpu_count`.
    """
    import torch

    extractor = TrackAExtractor(
        n_prompt=n_prompt, n_tokens=tokens.shape[1], n_layers=model.cfg.n_layers
    )
    names = {f"blocks.{i}.hook_resid_post" for i in layers}
    cache = {}

    def attention(pattern, hook):
        extractor.add_layer(hook.layer(), pattern[0].detach())
        return pattern

    # TransformerBridge fires the resid_post alias under its own hook name, so the
    # layer index comes from the hook rather than from the name that was requested.
    def residual(value, hook):
        cache[f"layer_{hook.layer()}"] = (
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
