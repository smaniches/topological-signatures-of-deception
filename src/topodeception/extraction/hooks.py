"""Track A inside the forward pass. Full attention patterns are never stored.

For a 32-layer, 32-head model at 512 tokens, one response is roughly half a gigabyte of
attention in bf16. Ten thousand responses would be five terabytes, which is why the
protocol forbids caching them. What leaves this class is one vector of per-head
divergences per response, about a thousand float32s, plus optional per-head control
statistics computed from the same pattern before it is discarded.

The hook keeps at most one layer of patterns alive at a time. Each layer's patterns are
reduced to contracted graphs on the device they live on, and `MTopDivBatch` runs one
Prim over several layers' graphs at once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..controls import attention_entropy, attention_mass_on_prompt
from ..track_a.mtopdiv import MTopDivBatch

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

        ex = TrackAExtractor(n_prompt=n_prompt, n_tokens=n_tokens, n_layers=model.cfg.n_layers)
        def hook(pattern, hook):              # pattern: (batch, head, query, key)
            ex.add_layer(hook.layer(), pattern[0].detach())
            return pattern                    # unchanged; we only read it
        model.run_with_hooks(tokens, fwd_hooks=[(name_filter, hook)])
        features = ex.finish()

    `add_layer` takes a torch tensor on any device or a numpy array, so the class is
    testable without a model; the per-head results come back as host arrays.

    `topology_heads`, global indices layer * n_heads + head in sorted order, restricts
    topology to those heads for frozen-monitor extraction; controls still use every head,
    and `finish` checks that every requested head was extracted.
    """

    def __init__(
        self,
        *,
        n_prompt: int,
        n_tokens: int,
        n_layers: int,
        compute_controls: bool = True,
        topology_heads: tuple[int, ...] | None = None,
    ) -> None:
        if not 1 <= n_prompt < n_tokens:
            raise ValueError(f"need 1 <= n_prompt < n_tokens, got {n_prompt} and {n_tokens}")
        if topology_heads is not None and (
            not topology_heads
            or tuple(sorted(set(topology_heads))) != topology_heads
            or any(not isinstance(h, int) or h < 0 for h in topology_heads)
        ):
            raise ValueError("topology heads must be sorted unique nonnegative indices")
        self.topology_heads = topology_heads
        self._seen_topology_heads: list[int] = []
        self._no_heads: list[int] = []
        self.n_prompt = n_prompt
        self.n_tokens = n_tokens
        self.compute_controls = compute_controls
        self._layers: list[int] = []
        self._topology = MTopDivBatch(n_prompt=n_prompt, n_tokens=n_tokens, n_layers=n_layers)
        self._ent: list[np.ndarray] = []
        self._mass: list[np.ndarray] = []

    def add_layer(self, layer: int, pattern) -> None:
        """pattern: (n_heads, n_tokens, n_tokens) for one layer. Not retained."""
        p = torch.as_tensor(pattern)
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
        if self.topology_heads is None:
            selected = p
        else:
            h = len(p)
            indices = [i for i in range(h) if layer * h + i in self.topology_heads]
            self._seen_topology_heads.extend(layer * h + i for i in indices)
            selected = p[indices]
        # A layer with no requested heads contributes no divergences.
        if len(selected):
            self._topology.add(layer, selected)
        else:
            self._no_heads.append(layer)
        if self.compute_controls:
            self._ent.append(attention_entropy(p, self.n_prompt).astype(np.float32))
            self._mass.append(attention_mass_on_prompt(p, self.n_prompt).astype(np.float32))

    def finish(self) -> ResponseFeatures:
        if not self._layers:
            raise RuntimeError("no layers were added; check the hook name filter")
        if (
            self.topology_heads is not None
            and tuple(sorted(self._seen_topology_heads)) != self.topology_heads
        ):
            raise ValueError("requested topology heads were not extracted")
        order = np.argsort(self._layers)  # layer-major, independent of hook firing order
        topology = self._topology.finish() | {
            layer: np.empty(0, dtype=np.float64) for layer in self._no_heads
        }
        div = np.concatenate([topology[self._layers[i]] for i in order]).astype(np.float32)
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
