"""Track A inside the forward pass. Full attention patterns are never stored.

For a 32-layer, 32-head model at 512 tokens, one response is roughly half a gigabyte of
attention in bf16. Ten thousand responses would be five terabytes, which is why the
protocol forbids caching them. What leaves this class is one vector of per-head
divergences per response, about a thousand float32s, plus optional per-head control
statistics computed from the same pattern before it is discarded.

The hook keeps at most one layer of patterns alive at a time and computes all of that
layer's heads at once through `mtop_div_heads`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..controls import attention_entropy, attention_mass_on_prompt
from ..track_a.mtopdiv import mtop_div_heads

__all__ = ["ResponseFeatures", "TrackAExtractor"]


@dataclass
class ResponseFeatures:
    """What one response leaves behind."""

    divergences: np.ndarray  # (n_layers * n_heads,) float32, layer-major
    entropy: np.ndarray  # (n_layers * n_heads,) float32
    prompt_mass: np.ndarray  # (n_layers * n_heads,) float32
    n_tokens: int
    n_prompt: int
    layers: tuple[int, ...] = field(default_factory=tuple)

    @property
    def n_response(self) -> int:
        return self.n_tokens - self.n_prompt


class TrackAExtractor:
    """Accumulates per-head statistics layer by layer, then hands back one record.

    Usage with TransformerLens, where the hook fires once per layer:

        ex = TrackAExtractor(n_prompt=n_prompt, n_tokens=n_tokens)
        def hook(pattern, hook):              # pattern: (batch, head, query, key)
            ex.add_layer(hook.layer(), pattern[0].detach().float().cpu().numpy())
            return pattern                    # unchanged; we only read it
        model.run_with_hooks(tokens, fwd_hooks=[(name_filter, hook)])
        features = ex.finish()

    `add_layer` is deliberately array-in, array-out: it takes numpy, so the class has no
    torch dependency and is testable without a model.
    """

    def __init__(self, *, n_prompt: int, n_tokens: int, compute_controls: bool = True) -> None:
        if not 1 <= n_prompt < n_tokens:
            raise ValueError(f"need 1 <= n_prompt < n_tokens, got {n_prompt} and {n_tokens}")
        self.n_prompt = n_prompt
        self.n_tokens = n_tokens
        self.compute_controls = compute_controls
        self._layers: list[int] = []
        self._div: list[np.ndarray] = []
        self._ent: list[np.ndarray] = []
        self._mass: list[np.ndarray] = []

    def add_layer(self, layer: int, pattern: np.ndarray) -> None:
        """pattern: (n_heads, n_tokens, n_tokens) for one layer. Not retained."""
        p = np.asarray(pattern)
        if p.ndim != 3:
            raise ValueError(f"expected (n_heads, n, n) for one layer, got {p.shape}")
        if p.shape[-1] != self.n_tokens:
            raise ValueError(
                f"pattern has {p.shape[-1]} tokens but the extractor was built for "
                f"{self.n_tokens}; the tokenisation and the hook disagree"
            )
        if layer in self._layers:
            raise ValueError(f"layer {layer} was added twice")
        self._layers.append(layer)
        self._div.append(mtop_div_heads(p, self.n_prompt).astype(np.float32))
        if self.compute_controls:
            self._ent.append(attention_entropy(p, self.n_prompt).astype(np.float32))
            self._mass.append(attention_mass_on_prompt(p, self.n_prompt).astype(np.float32))

    def finish(self) -> ResponseFeatures:
        if not self._layers:
            raise RuntimeError("no layers were added; check the hook name filter")
        order = np.argsort(self._layers)  # layer-major, independent of hook firing order
        div = np.concatenate([self._div[i] for i in order])
        if self.compute_controls:
            ent = np.concatenate([self._ent[i] for i in order])
            mass = np.concatenate([self._mass[i] for i in order])
        else:
            ent = np.zeros_like(div)
            mass = np.zeros_like(div)
        return ResponseFeatures(
            divergences=div,
            entropy=ent,
            prompt_mass=mass,
            n_tokens=self.n_tokens,
            n_prompt=self.n_prompt,
            layers=tuple(self._layers[i] for i in order),
        )
