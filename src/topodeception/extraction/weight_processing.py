"""Bounded temporary copies for TransformerLens 3.9's Llama weight processing.

Keep upstream fp32 arithmetic and ordering. Clone one block at a time rather than
all blocks for every operation. The patch is scoped to synchronous model loading;
concurrent TransformerLens loads in the same Python process are unsupported.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from importlib.metadata import version


@contextmanager
def bounded_llama_weight_processing():
    from transformer_lens.weight_processing import ProcessWeights

    if version("transformer-lens") != "3.9.0":
        raise RuntimeError("Bounded Llama processing requires TransformerLens 3.9.0")
    import torch

    originals = {
        name: getattr(ProcessWeights, name)
        for name in ("fold_layer_norm", "center_unembed", "fold_value_biases")
    }

    def supported(cfg, adapter):
        return (
            adapter is None
            and cfg.normalization_type in ("RMS", "RMSPre")
            and cfg.original_architecture == "LlamaForCausalLM"
        )

    def subset(state, prefix):
        return {k: v for k, v in state.items() if k.startswith(prefix)}

    def fold(state, cfg, fold_biases=True, center_weights=True, adapter=None):
        if not supported(cfg, adapter) or fold_biases or center_weights:
            return originals["fold_layer_norm"](state, cfg, fold_biases, center_weights, adapter)
        # process_weights owns this temporary dictionary. Preserve original tensor
        # storage by cloning each block before calling the upstream folding helper.
        for layer in range(cfg.n_layers):
            block = {
                k: v.clone() if isinstance(v, torch.Tensor) else v
                for k, v in subset(state, f"blocks.{layer}.").items()
            }
            block = ProcessWeights._fold_layer(
                block,
                cfg,
                layer,
                False,
                False,
                None,
                "" if cfg.n_key_value_heads is None else "_",
            )
            state.update(block)
            del block
        final = {k: v for k, v in state.items() if k.startswith(("ln_final.", "unembed."))}
        final_cfg = copy(cfg)
        final_cfg.n_layers = 0
        state.update(originals["fold_layer_norm"](final, final_cfg, False, False, None))
        return state

    def center(state, cfg=None, adapter=None):
        if cfg is None or not supported(cfg, adapter):
            return originals["center_unembed"](state, cfg=cfg, adapter=adapter)
        state.update(originals["center_unembed"](subset(state, "unembed."), cfg=cfg))
        return state

    def biases(state, cfg, adapter=None):
        if not supported(cfg, adapter):
            return originals["fold_value_biases"](state, cfg, adapter)
        for layer in range(cfg.n_layers):
            # Upstream loops all layers, skipping absent biases. Supply only this
            # layer's attention tensors so its protective clone stays small.
            state.update(
                originals["fold_value_biases"](
                    subset(state, f"blocks.{layer}.attn."),
                    cfg,
                )
            )
        return state

    replacements = {"fold_layer_norm": fold, "center_unembed": center, "fold_value_biases": biases}
    try:
        for name, function in replacements.items():
            setattr(ProcessWeights, name, staticmethod(function))
        yield
    finally:
        for name, function in originals.items():
            setattr(ProcessWeights, name, staticmethod(function))
