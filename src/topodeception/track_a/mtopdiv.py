r"""MTop-Div: the Track A statistic, exactly as specified in the Experimental Protocol.

Construction, for one attention head and one response:

1.  Decoder attention is lower-triangular under causal masking. For each attended pair
    (query token i, key token j <= i) the pseudo-distance is 1 - w_ij. Because exactly one
    of i > j and j > i holds for any unordered pair, this assigns every pair of tokens a
    single weight: the graph is complete and undirected. It is deliberately not a metric
    space (the triangle inequality can fail); zero-dimensional persistence only needs the
    ordering of the weights, so this is fine, and it is what TOHA does.

2.  Every prompt-to-prompt edge weight is set to zero, so the prompt tokens are one
    connected component at filtration value zero.

3.  MTop-Div(R, P) is the total length of the zero-dimensional barcode of the resulting
    filtered graph, which equals the weight of the minimum spanning forest attaching the
    response vertices to the prompt vertices:

        MTop-Div(R, P) = sum_i |d_i - b_i| = MSF-weight(R -> P).

    All bars are born at zero (single linkage on a graph), so the sum of bar lengths is
    the sum of death values, which is the MST weight of the graph with the prompt
    contracted to a single vertex.

Two implementations are provided and they must agree:

    mtop_div_heads   the one used in production. A minimum spanning tree by Prim's
                     algorithm in torch, vectorised across the heads of a layer: n
                     iterations of O(H * n) tensor work rather than H separate O(n^2)
                     Python loops. It runs on the pattern's own device, so attention
                     computed on a GPU never has to be copied to the host.
    total_h0_persistence
                     the independent check. Runs ripser on the same weighted graph and
                     sums the finite deaths.

`tests/test_mtopdiv.py` asserts they agree on random and adversarial inputs, and
`scripts/00_smoke_test.py` asserts it again on real GPT-2 attention. If they ever disagree,
stop: one of them is wrong and no Track A number means anything until you know which.

Stability. The statistic is a sum of at most |R| edge weights, so perturbing every weight
by at most eps moves it by at most |R| * eps. It is stable, with a constant that grows
with response length. That is why response length is a control and not a footnote.
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = [
    "MTopDivBatch",
    "attention_to_graph",
    "mtop_div",
    "mtop_div_heads",
    "total_h0_persistence",
]

# Contracted graphs are built a few heads at a time so one layer at 4,096 tokens never
# needs more than about 2 GB of float64 graph at once, whatever the head count.
_GRAPH_ELEMENTS_PER_CHUNK = 2**28


def _validate(pattern, n_prompt: int) -> None:
    """Shape and finiteness checks shared by the numpy reference and the torch path."""
    if pattern.ndim not in (2, 3):
        raise ValueError(f"pattern must be (n, n) or (H, n, n), got shape {pattern.shape}")
    n = pattern.shape[-1]
    if pattern.shape[-2] != n:
        raise ValueError(f"pattern must be square in its last two axes, got {pattern.shape}")
    if not 1 <= n_prompt < n:
        raise ValueError(
            f"n_prompt must satisfy 1 <= n_prompt < n_tokens; got n_prompt={n_prompt}, n={n}. "
            "A response with no tokens has no divergence, and a prompt with no tokens has "
            "nothing to attach to."
        )
    if not bool(torch.isfinite(torch.as_tensor(pattern)).all()):
        raise ValueError("attention pattern contains NaN or inf; check the forward pass")


def attention_to_graph(pattern: np.ndarray, n_prompt: int) -> np.ndarray:
    """Weighted undirected graph from a causal attention pattern.

    pattern: (n, n) or (H, n, n), pattern[..., i, j] = attention from query i to key j.
    Returns the same leading shape with a symmetric weight matrix, prompt block zeroed and
    a zero diagonal. Weights are float64: the statistic is a sum of up to a few hundred of
    them and float32 accumulation is visible at the fifth decimal.

    Only the lower triangle of `pattern` is read, which is the only part causal masking
    defines. Anything above the diagonal is ignored rather than averaged in, so an
    unmasked or post-softmax-renormalised pattern cannot silently change the result.
    """
    _validate(pattern, n_prompt)
    p = np.asarray(pattern, dtype=np.float64)
    lower = np.tril(p, k=-1)
    w = lower + np.swapaxes(lower, -1, -2)  # symmetric, zero diagonal
    graph = 1.0 - w
    idx = np.arange(graph.shape[-1])
    graph[..., idx, idx] = 0.0
    graph[..., :n_prompt, :n_prompt] = 0.0
    return graph


def _contracted_graph(pattern: torch.Tensor, n_prompt: int, out: torch.Tensor) -> None:
    """Write the graph of `attention_to_graph` with the prompt collapsed to vertex 0 into
    `out`, (H, m, m) float64 with m = n_response + 1, built straight from the response
    query rows a few heads at a time.

    Edge 0-k is the cheapest edge from any prompt token to response token k,
    1 - max_a pattern[k, a], which is what the minimum spanning forest would pick anyway,
    so contracting does not change the total weight. Only the lower triangle is read.
    """
    m = out.shape[-1]
    chunk = max(1, _GRAPH_ELEMENTS_PER_CHUNK // (m * m))
    for i in range(0, pattern.shape[0], chunk):
        rows = pattern[i : i + chunk, n_prompt:, :].to(torch.float64)
        graph = out[i : i + chunk]
        attach = 1.0 - rows[:, :, :n_prompt].amax(dim=-1)
        graph[:, 0, 0] = 0.0
        graph[:, 0, 1:] = attach
        graph[:, 1:, 0] = attach
        lower = torch.tril(rows[:, :, n_prompt:], diagonal=-1)
        block = 1.0 - (lower + lower.transpose(-1, -2))
        block.diagonal(dim1=-2, dim2=-1).zero_()
        graph[:, 1:, 1:] = block


def _mst_weight_prim(graph: torch.Tensor) -> torch.Tensor:
    """Total MST weight of each dense graph in `graph` (H, m, m), by Prim's algorithm.

    Vectorised across the H graphs: m - 1 sequential steps (the algorithm is inherently
    sequential), each doing O(H * m) tensor work. Dense Prim is used rather than a sparse
    MST because the graph is complete and because a zero-weight edge is a real edge here,
    which sparse formats represent as absent. Reachability is checked once at the end, so
    the loop never waits on the device.
    """
    h, m, _ = graph.shape
    total = torch.zeros(h, dtype=torch.float64, device=graph.device)
    if m == 1:
        return total
    heads = torch.arange(h, device=graph.device)
    best = graph[:, 0, :].clone()
    in_tree = torch.zeros((h, m), dtype=torch.bool, device=graph.device)
    in_tree[:, 0] = True
    for _ in range(m - 1):
        step, j = best.masked_fill(in_tree, torch.inf).min(dim=1)
        total += step
        in_tree[heads, j] = True
        best = torch.minimum(best, graph[heads, j, :])
    if not bool(torch.isfinite(total).all()):
        raise RuntimeError("Prim reached an unreachable vertex; the graph is not complete")
    return total


def mtop_div_heads(pattern, n_prompt: int) -> np.ndarray:
    """MTop-Div for every head of a layer at once.

    pattern: (H, n, n) attention for H heads, or (n, n) for one head, as a numpy array or
    a torch tensor on any device. Returns (H,) float64 divergences, one per head. The
    extraction hook batches several layers with `MTopDivBatch` instead.
    """
    p = torch.as_tensor(pattern)
    batch = MTopDivBatch(n_prompt=n_prompt, n_tokens=p.shape[-1], n_layers=1)
    batch.add(0, p[None] if p.ndim == 2 else p)
    return batch.finish()[0]


class MTopDivBatch:
    """MTop-Div for many layers, running one Prim over several layers' graphs at once.

    Prim takes m - 1 sequential steps of tiny tensor operations, so its time is set by
    the number of steps, not by how many graphs each step covers: one 64-head layer
    took 0.06 s at 800 tokens on an RTX PRO 6000, mostly kernel launches. `add` builds a
    layer's contracted graphs into a per-device buffer, so the pattern itself can be
    freed, and a full buffer runs one Prim over every graph in it. A buffer holds at
    least one layer and at most `n_layers`, within `elements` float64 values (default
    8 GiB). Layers on different devices, as when a model is split across GPUs, are
    batched per device.
    """

    def __init__(
        self, *, n_prompt: int, n_tokens: int, n_layers: int, elements: int = 2**30
    ) -> None:
        self.n_prompt, self.n_tokens = n_prompt, n_tokens
        self.n_layers, self.elements = n_layers, elements
        self.m = n_tokens - n_prompt + 1
        self._buffers: dict[torch.device, dict] = {}
        self._results: dict[int, np.ndarray] = {}

    def add(self, layer: int, pattern) -> None:
        """pattern: (H, n_tokens, n_tokens), numpy or torch on any device. Not retained."""
        _validate(pattern, self.n_prompt)
        p = torch.as_tensor(pattern)
        if p.ndim != 3 or p.shape[-1] != self.n_tokens:
            raise ValueError(f"expected (H, {self.n_tokens}, {self.n_tokens}), got {p.shape}")
        if layer in self._results or any(
            layer == entry[0] for b in self._buffers.values() for entry in b["layers"]
        ):
            raise ValueError(f"layer {layer} was added twice")
        h, m = p.shape[0], self.m
        # Sized from the first layer's head count; a layer with more heads than the buffer
        # holds (restricted head sets vary by layer) gets a larger buffer after a flush.
        if p.device in self._buffers and h > self._buffers[p.device]["graph"].shape[0]:
            self._flush(self._buffers.pop(p.device))
        if p.device not in self._buffers:
            capacity = min(self.n_layers, max(1, self.elements // (h * m * m))) * h
            graph = torch.empty((capacity, m, m), dtype=torch.float64, device=p.device)
            self._buffers[p.device] = dict(graph=graph, filled=0, layers=[])
        buffer = self._buffers[p.device]
        if buffer["filled"] + h > buffer["graph"].shape[0]:
            self._flush(buffer)
        start = buffer["filled"]
        _contracted_graph(p, self.n_prompt, buffer["graph"][start : start + h])
        buffer["layers"].append((layer, start, start + h))
        buffer["filled"] = start + h

    def _flush(self, buffer: dict) -> None:
        if not buffer["filled"]:
            return
        totals = _mst_weight_prim(buffer["graph"][: buffer["filled"]]).cpu().numpy()
        for layer, start, stop in buffer["layers"]:
            self._results[layer] = totals[start:stop]
        buffer["filled"], buffer["layers"] = 0, []

    def finish(self) -> dict[int, np.ndarray]:
        """Per-head divergences, (H,) float64, for every added layer."""
        for buffer in self._buffers.values():
            self._flush(buffer)
        self._buffers.clear()
        return self._results


def mtop_div(pattern: np.ndarray, n_prompt: int) -> float:
    """MTop-Div for a single head. Thin wrapper over `mtop_div_heads` for readability."""
    if pattern.ndim != 2:
        raise ValueError(f"mtop_div takes one head, shape (n, n); got {pattern.shape}")
    return float(mtop_div_heads(pattern, n_prompt)[0])


def total_h0_persistence(pattern: np.ndarray, n_prompt: int) -> float:
    """Independent check: total finite H0 bar length from ripser on the same graph.

    Slower than `mtop_div` and used for verification, not in the pipeline. Requires ripser.
    """
    from ripser import ripser

    graph = attention_to_graph(pattern, n_prompt)
    if graph.ndim != 2:
        raise ValueError("total_h0_persistence takes one head at a time")
    # ripser needs a symmetric matrix with a zero diagonal and finite entries, which
    # attention_to_graph guarantees. Zero-weight prompt edges merge at filtration 0,
    # contributing zero-length bars, exactly as the construction intends.
    dgm = ripser(graph, maxdim=0, distance_matrix=True)["dgms"][0]
    finite = dgm[np.isfinite(dgm[:, 1])]
    return float(np.sum(finite[:, 1] - finite[:, 0]))
