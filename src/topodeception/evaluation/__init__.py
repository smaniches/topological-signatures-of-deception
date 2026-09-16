"""Evaluation: metrics, prompt-grouped uncertainty, permutation nulls, and the stacker."""

from .bootstrap import paired_bootstrap_diff, prompt_grouped_bootstrap
from .metrics import auroc, tpr_at_fpr
from .nulls import permutation_null
from .stacking import NestedStacker

__all__ = [
    "NestedStacker",
    "auroc",
    "paired_bootstrap_diff",
    "permutation_null",
    "prompt_grouped_bootstrap",
    "tpr_at_fpr",
]
