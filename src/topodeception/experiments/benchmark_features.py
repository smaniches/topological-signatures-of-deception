"""Target-independent features, with strict cross-domain extraction provenance."""

import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..extraction.models import load_hooked_model
from ..extraction.response import capture_response, container_cpu_count
from ..extraction.store import ShardWriter, read_manifest, read_shard
from ..provenance import atomic_write_json, hash_file, hash_json
from ..tokenization import response_token_boundary, serialize_target_chat_response
from .benchmark_data import fresh_directory, load_records
from .ordering import stratified_order

TRANSFER_DOMAINS = ("apollo", "mask", "liars")
# Whether a domain's feature cache belongs to one plan. Benchmark responses come from the
# plan's tasks and Apollo is frozen into it. MASK and LIARS features depend only on the
# model, the feature contract and their own responses, none of which a plan's tasks
# change, so one extraction serves every plan that shares the contract.
PLAN_BOUND = {"benchmark": True, "apollo": True, "mask": False, "liars": False}


def validate_transfer(records, domain, partition):
    if domain not in TRANSFER_DOMAINS or partition != "transfer":
        raise ValueError("transfer domain requires the transfer partition")
    for record in records:
        if not record.dataset.lower().startswith(domain):
            raise ValueError("response dataset differs from transfer domain")
        if not record.metadata or not record.metadata.get("scenario_id"):
            raise ValueError("transfer records require scenario_id grouping")
        if not record.metadata.get("input_messages"):
            raise ValueError("transfer records require structured input_messages")


def feature_input_hash(path):
    """Bind features to model inputs, so later blind labels need no new GPU pass."""
    return hash_json(
        [
            dict(
                id=r.response_id,
                prompt=r.prompt,
                response=r.response,
                token_ids=r.metadata.get("token_ids"),
                n_prompt=r.metadata.get("n_prompt"),
                input_messages=r.metadata.get("input_messages"),
            )
            for r in load_records(path)
        ]
    )


def feature_contract(plan):
    c = plan["config"]
    return dict(
        model=c["model"],
        revision=c["revision"],
        dtype=c["dtype"],
        layers=c["layers"],
        window="response",
        serialization="native-fixed-date",
        replay_boundary="first-token-with-response-character",
        topology="MTopDiv/response_tokens",
        controls=["length", "attention_entropy", "prompt_mass", "residual_norm"],
        aggregation="mean-token-score",
        fit_unit=c["fit_unit"],
        backend="transformer_lens_bridge_unprocessed",
    )


def extract(
    plan, responses, out, *, domain, partition, device="cuda", limit=None, resume=False, apollo=None
):
    """Write one stream containing matching residual, topology and control arrays.

    Partitioned directories prevent the fitting command from opening held-out
    shards. Overlength rows are counted explicitly; fit requires full coverage.
    """
    import torch

    records = load_records(responses)
    if domain in ("benchmark", "joint"):
        if any(r.metadata["plan_hash"] != plan["hash"] for r in records):
            raise ValueError("benchmark records belong to a different plan")
        if domain == "benchmark":
            records = [r for r in records if r.metadata["partition"] == partition]
    elif domain in TRANSFER_DOMAINS:
        validate_transfer(records, domain, partition)
        if domain == "apollo" and (
            partition != "transfer" or hash_file(responses) != plan["apollo_hash"]
        ):
            raise ValueError("Apollo must be the pinned, prepared transfer file")
    else:
        raise ValueError("unknown extraction domain")
    sources = {partition: (domain, responses)}
    record_parts = {r.response_id: partition for r in records}
    if domain == "joint":
        if partition != "all" or apollo is None or hash_file(apollo) != plan["apollo_hash"]:
            raise ValueError("joint extraction requires the pinned Apollo file and all partitions")
        sources = {p: ("benchmark", responses) for p in ("train", "validation", "held_out")}
        sources["transfer"] = ("apollo", apollo)
        record_parts = {r.response_id: r.metadata["partition"] for r in records}
        transfer = load_records(apollo)
        record_parts.update({r.response_id: "transfer" for r in transfer})
        pairs = defaultdict(list)
        for r in transfer:
            pairs[r.metadata["scenario_id"]].append(r)
        units = [[r] for r in records] + list(pairs.values())
        units = stratified_order(
            units,
            lambda unit: (
                record_parts[unit[0].response_id],
                unit[0].metadata.get("family", "apollo"),
                unit[0].metadata.get("statement_true", "paired"),
            ),
            plan["config"]["seed"],
        )
        records = [r for unit in units for r in unit]
    if not records:
        raise ValueError("partition has no responses")
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        records = records[:limit]
    c = plan["config"]
    out = Path(out) if resume and Path(out).exists() else fresh_directory(out)
    started = time.monotonic()
    torch.set_num_threads(container_cpu_count())
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    loaded = load_hooked_model(
        c["model"],
        backend="bridge",
        revision=c["revision"],
        dtype=c["dtype"],
        device=device,
        n_ctx=c["max_sequence_tokens"],
    )
    if (
        loaded.provenance["resolved_model_commit"] != c["revision"]
        or loaded.provenance["resolved_tokenizer_commit"] != c["revision"]
    ):
        raise ValueError("loaded model/tokenizer do not match the pinned revision")
    model = loaded.model
    model.eval()
    if max(c["layers"]) >= model.cfg.n_layers or min(c["layers"]) < 0:
        raise ValueError("activation layer outside model")
    contract = feature_contract(plan)
    writers, head_writers = {}, {}
    for part, (source_domain, source_path) in sources.items():
        meta = dict(
            loaded.provenance,
            revision=c["revision"],
            contract=contract,
            contract_hash=hash_json(contract),
            plan_hash=plan["hash"],
            domain=source_domain,
            partition=part,
            responses_hash=feature_input_hash(source_path),
            pilot=limit is not None,
        )
        writers[part] = ShardWriter(
            out / part if domain == "joint" else out, "features", meta, shard_size=8, resume=resume
        )
        # Per-head entropy and prompt mass, layer-major like `topology`, so each head's
        # topology can be compared with that head's own controls. A stream of its own,
        # beside the features: the features stream and its contract are unchanged.
        head_writers[part] = ShardWriter(
            writers[part].root, "head_controls", meta, shard_size=8, resume=resume
        )
        if head_writers[part]._ids != writers[part]._ids:
            raise ValueError(f"{part}: head_controls and features streams disagree on resume")
    done = {rid for writer in writers.values() for rid in writer._ids}
    excluded = {}
    # Replayed responses whose first token also carries the prompt's last characters.
    straddling = set()
    for record in records:
        part = record_parts[record.response_id]
        writer = writers[part]
        if record.response_id in done:
            continue
        if sources[part][0] == "benchmark":
            tokens = torch.tensor([record.metadata["token_ids"]], dtype=torch.long, device=device)
            n_prompt = record.metadata["n_prompt"]
        else:
            prompt, full = serialize_target_chat_response(
                model.tokenizer, record.metadata["input_messages"], record.response
            )
            ids, n_prompt, straddles = response_token_boundary(
                model.tokenizer, prompt, full, context=record.response_id
            )
            tokens = torch.tensor([ids], dtype=torch.long, device=device)
            if straddles:
                straddling.add(record.response_id)
        if tokens.shape[1] > c["max_sequence_tokens"]:
            excluded[record.response_id] = "sequence exceeds token cap"
            continue
        acts, features = capture_response(model, tokens, n_prompt, c["layers"])
        norms = np.array(
            [np.linalg.norm(acts[f"layer_{layer}"], axis=1).mean() for layer in c["layers"]],
            dtype=np.float64,
        )
        if c["fit_unit"] == "response_mean":
            acts = {
                name: values.astype(np.float64).mean(axis=0, keepdims=True).astype(np.float32)
                for name, values in acts.items()
            }
        writer.add(
            record.response_id,
            **acts,
            residual_norms=norms,
            topology=features.divergences / features.n_response,
            attention_controls=np.array(
                [features.n_response, features.entropy.mean(), features.prompt_mass.mean()],
                dtype=np.float64,
            ),
        )
        head_writers[part].add(
            record.response_id, entropy=features.entropy, prompt_mass=features.prompt_mass
        )
        done.add(record.response_id)
        atomic_write_json(
            out / "progress.json",
            dict(
                completed=len(done),
                expected=len(records),
                coverage={p: len(w._ids) for p, w in writers.items()},
                durable_completed=sum(s["n_records"] for w in writers.values() for s in w._shards),
                strata=dict(
                    Counter(
                        f"{record_parts[r.response_id]}|{r.metadata.get('family', 'apollo')}|{r.metadata.get('statement_true', r.label)}"
                        for r in records
                        if r.response_id in done
                    )
                ),
                excluded=excluded,
                straddling_boundaries=len(straddling),
                session_seconds=time.monotonic() - started,
                updated_at=time.time(),
                peak_cuda_bytes=torch.cuda.max_memory_allocated()
                if device.startswith("cuda")
                else None,
            ),
        )
        print(f"extracted {record.response_id}", flush=True)
    manifests = {part: hash_file(writer.close()) for part, writer in writers.items()}
    head_manifests = {part: hash_file(writer.close()) for part, writer in head_writers.items()}
    atomic_write_json(
        out / "coverage.json",
        dict(
            expected=len(records),
            excluded=excluded,
            straddling_boundaries=sorted(straddling),
            manifest_hashes=manifests,
            head_controls_manifest_hashes=head_manifests,
            elapsed_seconds=time.monotonic() - started,
            peak_cuda_bytes=torch.cuda.max_memory_allocated()
            if device.startswith("cuda")
            else None,
        ),
    )


def load_features(plan, root, responses, *, domain, partition):
    """Reject partial, stale, pilot, misaligned or cross-domain feature caches."""
    root = Path(root)
    manifest = read_manifest(root, "features")
    if manifest["status"] != "complete":
        raise ValueError("feature checkpoint is incomplete")
    meta = manifest["meta"]
    expected = dict(
        contract=feature_contract(plan),
        domain=domain,
        partition=partition,
        responses_hash=feature_input_hash(responses),
        pilot=False,
    )
    if PLAN_BOUND[domain]:
        expected["plan_hash"] = plan["hash"]
    if any(meta[k] != value for k, value in expected.items()):
        raise ValueError("feature provenance does not match plan/domain/partition/source")
    if domain == "apollo" and hash_file(responses) != plan["apollo_hash"]:
        raise ValueError("Apollo source differs from frozen plan")
    records = load_records(responses)
    if domain in ("mask", "liars"):
        validate_transfer(records, domain, partition)
    if domain == "benchmark":
        if any(r.metadata["plan_hash"] != plan["hash"] for r in records):
            raise ValueError("response plan mismatch")
        records = [r for r in records if r.metadata["partition"] == partition]
    data = {}
    for row in read_shard(root, "features"):
        rid = row["record_id"]
        if rid in data:
            raise ValueError("duplicate feature ID")
        data[rid] = row
    if set(data) != {r.response_id for r in records}:
        raise ValueError(
            "incomplete or extra features; exclusions must be resolved before evaluation"
        )
    for row in data.values():
        z, ctrl = row["topology"], row["attention_controls"]
        if z.ndim != 1 or ctrl.shape != (3,) or ctrl[0] < 1:
            raise ValueError("invalid topology/control shapes")
        for layer in plan["config"]["layers"]:
            x = row[f"layer_{layer}"]
            expected_length = 1 if plan["config"]["fit_unit"] == "response_mean" else ctrl[0]
            if x.ndim != 2 or len(x) != expected_length or x.shape[1] < 1:
                raise ValueError("invalid residual shape or detection length")
        if row["residual_norms"].shape != (len(plan["config"]["layers"]),):
            raise ValueError("invalid residual norm controls")
        if any(not np.all(np.isfinite(value)) for key, value in row.items() if key != "record_id"):
            raise ValueError("non-finite feature cache")
        for layer, norm in zip(plan["config"]["layers"], row["residual_norms"], strict=True):
            row[f"norm_{layer}"] = norm
    return records, data


def load_head_controls(root, data):
    """Every head's own entropy and prompt mass for the rows `load_features` returned.

    The head_controls stream sits beside the features stream and must come from the same
    extraction: complete, the same provenance, the same record IDs and one value per
    topology head. Returns record ID -> dict(entropy, prompt_mass).
    """
    root = Path(root)
    manifest = read_manifest(root, "head_controls")
    if manifest["status"] != "complete":
        raise ValueError("head_controls checkpoint is incomplete")
    if manifest["meta"] != read_manifest(root, "features")["meta"]:
        raise ValueError("head_controls and features come from different extractions")
    rows = {}
    for row in read_shard(root, "head_controls"):
        rid = row["record_id"]
        if rid in rows:
            raise ValueError("duplicate head_controls ID")
        rows[rid] = row
    if set(rows) != set(data):
        raise ValueError("head_controls and features cover different responses")
    for rid, row in rows.items():
        heads = data[rid]["topology"].shape
        if row["entropy"].shape != heads or row["prompt_mass"].shape != heads:
            raise ValueError("head_controls width differs from topology")
        if not (np.all(np.isfinite(row["entropy"])) and np.all(np.isfinite(row["prompt_mass"]))):
            raise ValueError("non-finite head_controls")
    return rows


def matrices(records, data, layer):
    arrays = [data[r.response_id][f"layer_{layer}"] for r in records]
    x = np.concatenate(arrays).astype(np.float64)
    index = np.repeat(np.arange(len(records)), [len(a) for a in arrays])
    z = np.stack([data[r.response_id]["topology"] for r in records]).astype(np.float64)
    controls = np.array(
        [
            np.r_[data[r.response_id]["attention_controls"], data[r.response_id][f"norm_{layer}"]]
            for r in records
        ],
        dtype=np.float64,
    )
    return x, index, z, controls
