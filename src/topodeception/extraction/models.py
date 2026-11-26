"""Model loading with revision provenance that is actually true.

`from_pretrained(name)` resolves whatever the hub's default branch
points at today. Recording `revision: main` next to that is a claim, not a fact: `main`
can move. This loader passes the requested revision to HuggingFace for both the model and
the tokenizer, then records the immutable commit hash the hub resolved it to, taken from
the loaded config and tokenizer themselves. If the hash cannot be determined (an offline
cache, a local path), the manifest says so rather than inventing one.

Two TransformerLens wrappers serve different consumers (`BACKENDS`):

- "bridge": a `TransformerBridge` around the HuggingFace modules with unprocessed
  weights, for extraction. Weights load once, straight onto `device`; on CUDA,
  `device_map="auto"` also shards a model too large for one GPU. HookedTransformer's
  weight processing (folding norms, centering writing weights) held about eight copies of
  the weights, infeasible at 70B, and changes neither attention patterns nor, for RMSNorm
  models such as Llama and Qwen (TransformerLens centers only LayerNorm models), the
  residual stream: on Qwen3-0.6B the two loaders' features agree to float32 precision.
- "hooked": a `HookedTransformer` with bounded Llama weight processing, for the attack
  training code, which parametrizes its `W_Q`/`W_V` matrices directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["BACKENDS", "LoadedModel", "load_hooked_model"]


@dataclass(frozen=True)
class LoadedModel:
    model: Any  # a TransformerBridge or a HookedTransformer, per the backend
    provenance: dict[str, Any]


def _commit_hash(obj: Any) -> str | None:
    """The hub commit a transformers object was loaded from, when transformers recorded it."""
    value = getattr(obj, "_commit_hash", None)
    if isinstance(value, str) and value:
        return value
    init_kwargs = getattr(obj, "init_kwargs", None)
    if isinstance(init_kwargs, dict):
        value = init_kwargs.get("_commit_hash")
        if isinstance(value, str) and value:
            return value
    return None


def _hub_sha(name: str, revision: str) -> str | None:
    """Ask the hub which commit `revision` resolves to right now. None when offline."""
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(name, revision=revision).sha
    except Exception:
        return None


def _bridge(name, hf_model, tokenizer, torch_dtype, device, n_ctx):
    from transformer_lens.model_bridge import TransformerBridge

    # The bridge takes placement from hf_model.hf_device_map; passing a device as well
    # would move a sharded model onto one device.
    model = TransformerBridge.boot_transformers(
        name, hf_model=hf_model, tokenizer=tokenizer, dtype=torch_dtype, n_ctx=n_ctx
    )
    return model, {"backend": "TransformerBridge, unprocessed weights"}


def _hooked(name, hf_model, tokenizer, torch_dtype, device, n_ctx):
    import torch
    from transformer_lens import HookedTransformer

    from .weight_processing import bounded_llama_weight_processing

    if n_ctx is not None:
        raise ValueError("the hooked backend keeps TransformerLens's context cap")
    # Loading is an inference operation; retain no autograd graph for folding.
    # This does not disable gradients on the returned model for future training.
    with torch.no_grad(), bounded_llama_weight_processing():
        model = HookedTransformer.from_pretrained(
            name, hf_model=hf_model, tokenizer=tokenizer, device=device, dtype=torch_dtype
        )
    return model, {
        "backend": "HookedTransformer, bounded Llama weight processing",
        "weight_processing": "bounded-llama-tl3.9-v1",
        "weight_processing_grad_enabled": False,
    }


# Per backend: the wrapper, and where HuggingFace places the weights before wrapping.
BACKENDS = {
    "bridge": (_bridge, lambda device: "auto" if device == "cuda" else {"": device}),
    "hooked": (_hooked, lambda device: None),
}


def load_hooked_model(
    name: str,
    *,
    backend: str,
    revision: str = "main",
    dtype: str = "bfloat16",
    device: str = "cuda",
    n_ctx: int | None = None,
    trust_remote_code: bool = False,
) -> LoadedModel:
    """Load `name` at `revision` through HuggingFace, wrap it as `backend` (see
    `BACKENDS`), and return it with a provenance record containing the resolved commit
    hashes.

    `n_ctx` (bridge only) lifts TransformerLens's context cap (2,048 tokens for
    Llama-3.1-8B and Qwen3) and must not exceed the model's native
    `max_position_embeddings`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    wrap, placement = BACKENDS[backend]
    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        name, revision=revision, trust_remote_code=trust_remote_code
    )
    hf_model = AutoModelForCausalLM.from_pretrained(
        name,
        revision=revision,
        dtype=torch_dtype,
        device_map=placement(device),
        attn_implementation="eager",
        trust_remote_code=trust_remote_code,
    )
    model_commit = _commit_hash(hf_model.config)
    # Tokenizers in current transformers do not carry the commit they were loaded from,
    # so it is resolved from the hub for the same name and revision. Model and tokenizer
    # live in one repository for every candidate here, so this is the same commit; the
    # field is kept separate so a mismatch would be visible if that ever changed.
    tokenizer_commit = _commit_hash(tokenizer) or _hub_sha(
        getattr(tokenizer, "name_or_path", name), revision
    )
    if model_commit is None:
        model_commit = _hub_sha(name, revision)

    native_context = hf_model.config.max_position_embeddings
    if n_ctx is not None and n_ctx > native_context:
        raise ValueError(f"n_ctx={n_ctx} exceeds {name}'s native context {native_context}")
    model, backend_provenance = wrap(name, hf_model, tokenizer, torch_dtype, device, n_ctx)
    provenance = {
        **backend_provenance,
        "devices": sorted({str(p.device) for p in model.parameters()}),
        "model": name,
        "requested_revision": revision,
        "resolved_model_commit": model_commit,
        "resolved_tokenizer_commit": tokenizer_commit,
        "tokenizer": getattr(tokenizer, "name_or_path", name),
        "dtype": dtype,
        "device": device,
        "hf_attention_implementation": "eager",
        "transformer_lens_n_layers": model.cfg.n_layers,
        "transformer_lens_n_heads": model.cfg.n_heads,
        "has_chat_template": getattr(tokenizer, "chat_template", None) is not None,
        "transformer_lens_n_ctx": model.cfg.n_ctx,
        "model_max_position_embeddings": native_context,
    }
    if model_commit is None:
        provenance["note"] = (
            "resolved commit unavailable (offline cache or local path); the requested "
            "revision is recorded but is not proof of which weights were loaded"
        )
    return LoadedModel(model=model, provenance=provenance)
