"""Topological Signatures of Deception: comparing persistent homology with linear probes.

SPAR Fall 2026. The package is organised by the objects in the Experimental Protocol:

    splits       one committed prompt-disjoint partition, hashed
    extraction   one forward pass per response; per-head divergences and selected-layer
                 activations out, full attention patterns never stored
    track_a      MTop-Div per head per response, and greedy head selection
    track_b      batch-level activation point clouds (conditional pilot)
    probe        the Apollo-style linear probe baseline
    controls     length, attention-statistic, and norm controls; residualisation
    evaluation   AUROC, TPR at a fixed FPR, prompt-grouped paired bootstrap, permutation nulls
    attacks      Stage 3a
    provenance   what makes a number reportable

Nothing in this package prints a metric without a validation method attached; see
`topodeception.provenance` and CONTRIBUTING.md.
"""

__version__ = "0.1.0"
