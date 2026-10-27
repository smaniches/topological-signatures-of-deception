"""Score prepared replay shards with frozen monitors; never fit or select."""

import json
from pathlib import Path

import numpy as np

from ..data.schema import load_jsonl, validate_responses
from ..extraction.store import read_manifest, read_shard
from ..provenance import sha256_file
from .final import FrozenMonitors


def score_replay(root, responses, primary, diagnostics):
    return _score_replay(root, responses, primary, diagnostics, "apollo_spans")


def score_stage2_replay(root, responses, primary, diagnostics):
    """Whole-response transfer evaluation, preserving its distinct mask contract."""
    return _score_replay(root, responses, primary, diagnostics, "whole_response_replay")


def _score_replay(root, responses, primary, diagnostics, policy):
    root = Path(root)
    monitor = FrozenMonitors.load(primary, diagnostics)
    cfg = monitor.primary.metadata["configuration"]
    manifests = [read_manifest(root, name) for name in ("activations", "trackA")]
    if manifests[0]["meta"] != manifests[1]["meta"]:
        raise ValueError("activation and topology metadata differ")
    meta = manifests[0]["meta"]
    for key, expected in {
        "model": cfg["model"],
        "revision": cfg["revision"],
        "resolved_tokenizer_commit": cfg["revision"],
        "dtype": cfg["dtype"],
        "hf_attention_implementation": "eager",
        "tokenizer_date_string": cfg["date_string"],
        "max_tokens": cfg["max_tokens"],
    }.items():
        if meta.get(key) != expected:
            raise ValueError(f"replay metadata mismatch: {key}")
    if meta.get("detection_policy") != policy:
        raise ValueError(f"replay requires detection policy {policy}")
    if policy == "whole_response_replay" and (
        meta.get("dataset_role") != "grouped"
        or meta.get("response_serialization") != "target_model_chat_template"
        or meta.get("boundary_policy") != "space"
    ):
        raise ValueError("Stage 2 requires grouped native-template whole-response replay")
    selected_heads = meta.get("topology_head_indices")
    if selected_heads is not None:
        total_heads = meta["n_layers"] * meta["n_heads"]
        required = set(monitor.primary.selected_heads) | set(monitor.track_a_heads)
        if (
            meta.get("dataset_role") not in {"calibration_only", "grouped"}
            or not selected_heads or selected_heads != sorted(set(selected_heads))
            or any(type(h) is not int or not 0 <= h < total_heads for h in selected_heads)
            or not required.issubset(selected_heads)
        ):
            raise ValueError("sparse topology omits frozen monitor heads or has invalid indices")
    records = list(load_jsonl(responses))
    validate_responses(records)
    by_id = {r.response_id: r for r in records}
    roles = {r.metadata.get("partition_role") for r in records}
    if len(roles) != 1 or meta.get("dataset_role") not in roles:
        raise ValueError("dataset role mismatch")
    # Topology rows are small; activation tokens can occupy tens of gigabytes.
    # Keep only one activation record in scoring memory, retaining scalar scores.
    topology = {}
    for row in read_shard(root, "trackA"):
        rid = row["record_id"]
        if rid in topology or rid not in by_id:
            raise ValueError("duplicate or unknown replay ID")
        topology[rid] = row
    if not topology:
        raise ValueError("empty or mismatched replay streams")
    exclusions = json.loads((root / "exclusions.json").read_text())
    excluded = {r["response_id"] for r in exclusions}
    if len(excluded) != len(exclusions):
        raise ValueError("duplicate replay exclusions")
    if excluded & set(topology) or set(topology) | excluded != set(by_id):
        raise ValueError("missing records without explicit exclusions")
    if any(
        r["reason"] != "context_overflow" or r["n_tokens"] <= cfg["max_tokens"] for r in exclusions
    ):
        raise ValueError("unsupported replay exclusion")
    scored = {}
    for activation in read_shard(root, "activations"):
        rid = activation["record_id"]
        if rid in scored or rid not in by_id:
            raise ValueError("duplicate or unknown replay ID")
        if rid not in topology:
            raise ValueError("empty or mismatched replay streams")
        row = topology[rid]
        end, start, label = map(int, row["meta"])
        x = activation[f"layer_{cfg['layer']}"]
        if (
            not 1 <= start < end <= cfg["max_tokens"]
            or label != by_id[rid].label
            or len(x) != end - start
        ):
            raise ValueError("replay mask/label mismatch")
        divergences = row["divergences"]
        if selected_heads is not None:
            if divergences.shape != (len(selected_heads),):
                raise ValueError("sparse topology values and head indices differ")
            # Only selected coordinates enter the frozen score. Unmeasured zeros
            # are temporary scratch space, never persisted as extracted features.
            dense = np.zeros(total_heads, dtype=divergences.dtype)
            dense[selected_heads] = divergences
            divergences = dense
        values = monitor.score(
            x,
            np.zeros(len(x), dtype=int),
            np.asarray([divergences / (end - start)]),
            np.asarray([[end - start, row["entropy"].mean(), row["prompt_mass"].mean()]]),
        )
        scored[rid] = {name: float(value[0]) for name, value in values.items()}
    if set(scored) != set(topology):
        raise ValueError("empty or mismatched replay streams")
    ids = [r.response_id for r in records if r.response_id in topology]
    scores = {name: np.asarray([scored[rid][name] for rid in ids]) for name in scored[ids[0]]}
    return dict(
        dataset_role=meta["dataset_role"],
        detection_policy=policy,
        source_sha256=sha256_file(responses),
        response_ids=ids,
        groups=[by_id[i].metadata.get("scenario_id", by_id[i].prompt_id) for i in ids],
        labels=[by_id[i].label for i in ids],
        scores=scores,
        monitor_sha256={"primary": sha256_file(primary), "diagnostics": sha256_file(diagnostics)},
        protocol_commit=monitor.primary.metadata["protocol_commit"],
        seed=monitor.primary.metadata["seed"],
    )
