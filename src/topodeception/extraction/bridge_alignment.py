"""Validation-only arithmetic ablations for pinned Llama Bridge 3.9.

No weights, labels or production loaders are changed. These overrides align
operation ordering with the frozen legacy runtime; they are not an upstream fix.
"""
from contextlib import contextmanager
from importlib.metadata import version
from types import MethodType


@contextmanager
def legacy_bridge_arithmetic(bridge, *, sin, cos, norm=True, rope=True, scale=True,
                             linear_bias=False):
    import math

    import torch
    from transformer_lens.model_bridge.supported_architectures.llama import LlamaArchitectureAdapter

    if version("transformer-lens") != "3.9.0" or not isinstance(bridge.adapter, LlamaArchitectureAdapter):
        raise ValueError("alignment is restricted to pinned Llama Bridge")
    if not bridge.compatibility_mode:
        raise ValueError("enable weight compatibility before arithmetic ablations")
    saved, attributes, hooks = [], [], []
    stats = {"norm": 0, "rope": 0, "scale": 0}

    def replace(obj, function):
        # Restore an inherited method by deleting the instance override.
        saved.append((obj, obj.__dict__.get("forward")))
        object.__setattr__(obj, "forward", MethodType(function, obj))

    original_forward = bridge.forward

    def checked_forward(self, *args, **kwargs):
        mask = kwargs.get("attention_mask")
        if mask is not None and not bool(torch.all(torch.as_tensor(mask) == 1)):
            raise ValueError("legacy arithmetic supports only unpadded inputs")
        if kwargs.get("past_key_values") is not None:
            raise ValueError("legacy arithmetic does not support KV-cached inputs")
        return original_forward(*args, **kwargs)

    def normalize(self, x, **kwargs):
        stats["norm"] += 1
        return self.hook_out(self._python_norm_forward(self.hook_in(x)))

    def rotary(self, x, position_ids, **kwargs):
        stats["rope"] += 1
        self.hook_in(x)
        if position_ids.min() < 0 or position_ids.max() >= sin.shape[0]:
            raise ValueError("position exceeds validated rotary table")
        return self.hook_cos(cos[position_ids]), self.hook_sin(sin[position_ids])

    def fused_zero_bias(self, x):
        stats["linear"] += 1
        bias = self.bias
        if bias is None:
            bias = torch.zeros(self.weight.shape[0], device=x.device, dtype=x.dtype)
        # Legacy Unembed explicitly materializes W_U.T.contiguous().
        weight = self.weight.contiguous() if self is bridge.unembed.original_component else self.weight
        return torch.nn.functional.linear(x, weight, bias)

    try:
        replace(bridge, checked_forward)
        if linear_bias:
            stats["linear"] = 0
            stats["mlp_bias_components"] = 0
            components = [bridge.unembed.original_component]
            for block in bridge.blocks:
                components.extend(c.original_component for c in
                                  (block.attn.q, block.attn.k, block.attn.v, block.attn.o))
                # GatedMLP's compatibility path calls F.linear directly rather
                # than invoking its wrapped down_proj.forward.
                previous = block.mlp._processed_b_out
                attributes.append((block.mlp, "_processed_b_out", previous))
                if previous is None:
                    weight = block.mlp._processed_W_out
                    object.__setattr__(block.mlp, "_processed_b_out",
                                       torch.zeros(weight.shape[0], dtype=weight.dtype, device=weight.device))
                stats["mlp_bias_components"] += 1
            for component in components:
                if not isinstance(component, torch.nn.Linear):
                    raise ValueError("expected unquantized linear projection")
                replace(component, fused_zero_bias)
        if norm:
            for component in [bridge.ln_final] + [n for b in bridge.blocks for n in (b.ln1, b.ln2)]:
                if not torch.equal(component.weight, torch.ones_like(component.weight)):
                    raise ValueError("RMS weights must already be folded")
                replace(component, normalize)
        if rope:
            if sin.device != next(bridge.parameters()).device or cos.dtype != bridge.cfg.dtype:
                raise ValueError("rotary tables must match model device/dtype")
            replace(bridge.rotary_emb, rotary)
        if scale:
            for layer in range(bridge.cfg.n_layers):
                values = {}

                def remember(value, hook, name, values=values):
                    values[name] = value
                    return value

                def scores(value, hook, values=values):
                    stats["scale"] += 1
                    q, k = values.pop("q"), values.pop("k")
                    if q.shape[2] != k.shape[2]:
                        k = k.repeat_interleave(q.shape[2] // k.shape[2], dim=2)
                    aligned = (q.transpose(1, 2) @ k.permute(0, 2, 3, 1)) / math.sqrt(q.shape[-1])
                    # This experiment only supports full, unpadded causal sequences.
                    causal = torch.ones_like(value, dtype=torch.bool).tril()
                    if not torch.isneginf(value.masked_select(~causal)).all():
                        raise ValueError("expected compatibility causal mask")
                    return aligned.masked_fill(~causal, -torch.inf)

                hooks.extend([
                    (f"blocks.{layer}.attn.hook_rot_q", lambda v, hook, f=remember: f(v, hook, "q")),
                    (f"blocks.{layer}.attn.hook_rot_k", lambda v, hook, f=remember: f(v, hook, "k")),
                    (f"blocks.{layer}.attn.hook_attn_scores", scores),
                ])
        with bridge.hooks(fwd_hooks=hooks):
            yield stats
    finally:
        for obj, name, previous in reversed(attributes):
            object.__setattr__(obj, name, previous)
        for obj, previous in reversed(saved):
            if previous is None:
                object.__delattr__(obj, "forward")
            else:
                object.__setattr__(obj, "forward", previous)
