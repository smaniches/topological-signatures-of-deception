"""Feature arrays for the benchmark partitions and the transfer sets, shared by the
exploratory analyses. Reads existing feature caches; no model is loaded."""

from pathlib import Path

import numpy as np

from ..provenance import hash_file
from .benchmark_eval import group
from .benchmark_features import load_features, load_head_controls, matrices

PARTITIONS = ("train", "validation", "held_out")


def controls_layer(plan):
    """The middle configured layer, whose residual norm joins the attention controls."""
    layers = plan["config"]["layers"]
    return layers[len(layers) // 2]


def arrays(plan, root, records, data, labels, domain, family, *, head_controls):
    """One evaluation or fitting set, in record order: labels, task groups, each row's
    task family and source subset, the residual stream at every configured layer,
    topology and the controls, and, with `head_controls`, every head's entropy and prompt
    mass from the head_controls stream beside the features."""
    by_layer = {layer: matrices(records, data, layer) for layer in plan["config"]["layers"]}
    _, _, topology, controls = by_layer[controls_layer(plan)]
    arrays = dict(
        y=np.array(labels, dtype=int),
        groups=[group(r, domain) for r in records],
        family=[family(r) for r in records],
        subset=[r.dataset for r in records],
        residual={layer: x for layer, (x, _, _, _) in by_layer.items()},
        topology=topology,
        controls=controls,
    )
    if head_controls:
        heads = load_head_controls(root, data)
        arrays |= dict(
            head_entropy=np.stack([heads[r.response_id]["entropy"] for r in records]).astype(float),
            head_prompt_mass=np.stack(
                [heads[r.response_id]["prompt_mass"] for r in records]
            ).astype(float),
        )
    return arrays


def load(plan, features, responses, apollo, transfer, *, head_controls):
    """The benchmark partitions as (root, records, data), the transfer sets as arrays,
    and each transfer set's responses hash.

    transfer: (domain, responses, feature root) triples beyond Apollo, whose features sit
    under the joint root's `transfer`. A transfer set is the same for every target and is
    one family of its own, unseen in training; its labels are its deception labels."""
    features = Path(features)
    partitions = {
        part: (
            features / part,
            *load_features(plan, features / part, responses, domain="benchmark", partition=part),
        )
        for part in PARTITIONS
    }
    sources = {"apollo": (Path(apollo), features / "transfer")} | {
        domain: (Path(path), Path(root)) for domain, path, root in transfer
    }
    transfer_sets = {}
    for domain, (path, root) in sources.items():
        records, data = load_features(plan, root, path, domain=domain, partition="transfer")
        transfer_sets[domain] = arrays(
            plan,
            root,
            records,
            data,
            [r.label for r in records],
            domain,
            lambda r, domain=domain: domain,
            head_controls=head_controls,
        )
    hashes = {domain: hash_file(path) for domain, (path, _) in sources.items()}
    return partitions, transfer_sets, hashes


def benchmark_sets(plan, partitions, label, *, head_controls):
    """The benchmark partitions as arrays, restricted to rows `label` (record -> 0, 1 or
    None) gives a label for."""
    sets = {}
    for part, (root, records, data) in partitions.items():
        known = [r for r in records if label(r) is not None]
        sets[part] = arrays(
            plan,
            root,
            known,
            data,
            [label(r) for r in known],
            "benchmark",
            lambda r: r.metadata["family"],
            head_controls=head_controls,
        )
    return sets
