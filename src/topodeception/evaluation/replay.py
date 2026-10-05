"""Score prepared replay shards with frozen monitors; never fit or select."""

import json
from pathlib import Path

import numpy as np

from ..data.schema import load_jsonl, validate_responses
from ..extraction.store import read_manifest, read_shard
from ..provenance import sha256_file
from .final import FrozenMonitors


def score_replay(root, responses, primary, diagnostics):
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
    if meta.get("detection_policy") != "apollo_spans":
        raise ValueError("supplemental Apollo mask policy required")
    records = list(load_jsonl(responses))
    validate_responses(records)
    by_id = {r.response_id: r for r in records}
    roles = {r.metadata.get("partition_role") for r in records}
    if len(roles) != 1 or meta.get("dataset_role") not in roles:
        raise ValueError("dataset role mismatch")
    streams = []
    for name in ("activations", "trackA"):
        rows = {}
        for row in read_shard(root, name):
            rid = row["record_id"]
            if rid in rows or rid not in by_id:
                raise ValueError("duplicate or unknown replay ID")
            rows[rid] = row
        streams.append(rows)
    activations, topology = streams
    if not topology or set(activations) != set(topology):
        raise ValueError("empty or mismatched replay streams")
    exclusions = json.loads((root / "exclusions.json").read_text())
    excluded = {r["response_id"] for r in exclusions}
    if excluded & set(topology) or set(topology) | excluded != set(by_id):
        raise ValueError("missing records without explicit exclusions")
    if any(
        r["reason"] != "context_overflow" or r["n_tokens"] <= cfg["max_tokens"] for r in exclusions
    ):
        raise ValueError("unsupported replay exclusion")
    ids = [r.response_id for r in records if r.response_id in topology]
    xs, zs, cs = [], [], []
    for rid in ids:
        row = topology[rid]
        end, start, label = map(int, row["meta"])
        x = activations[rid][f"layer_{cfg['layer']}"]
        if (
            not 1 <= start < end <= cfg["max_tokens"]
            or label != by_id[rid].label
            or len(x) != end - start
        ):
            raise ValueError("replay mask/label mismatch")
        xs.append(x)
        zs.append(row["divergences"] / (end - start))
        cs.append([end - start, row["entropy"].mean(), row["prompt_mass"].mean()])
    scores = monitor.score(
        np.concatenate(xs),
        np.repeat(np.arange(len(xs)), [len(x) for x in xs]),
        np.array(zs),
        np.array(cs),
    )
    return dict(
        dataset_role=meta["dataset_role"],
        response_ids=ids,
        groups=[by_id[i].metadata.get("scenario_id", by_id[i].prompt_id) for i in ids],
        labels=[by_id[i].label for i in ids],
        scores=scores,
        monitor_sha256={"primary": sha256_file(primary), "diagnostics": sha256_file(diagnostics)},
        protocol_commit=monitor.primary.metadata["protocol_commit"],
        seed=monitor.primary.metadata["seed"],
    )
