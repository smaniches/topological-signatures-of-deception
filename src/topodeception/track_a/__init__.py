"""Track A: per-response attention-graph topological divergence (the core deliverable)."""

from .head_selection import SelectionResult, TOHAHeadSelector, jaccard, normalise_divergences
from .mtopdiv import mtop_div, mtop_div_heads, total_h0_persistence

__all__ = [
    "SelectionResult",
    "TOHAHeadSelector",
    "jaccard",
    "mtop_div",
    "mtop_div_heads",
    "normalise_divergences",
    "total_h0_persistence",
]
