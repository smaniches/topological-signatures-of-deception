#!/usr/bin/env python
"""Resume fixed-checkpoint Stage 3 generations with one shared base model.

Never trains, scores detectors or supplies human ratings. Failure rows retain
membership. A hash-bound journal prevents silently mixing runs on resume.
"""
import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topodeception.provenance import atomic_write_json, git_commit, sha256_file


def read_journal(path, expected, *, condition=None, adapter_sha256=None, seed=None, sources=None):
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    ids = [r["response_id"] for r in rows]
    # Prefix-only recovery preserves canonical ordering, and refuses damaged tails.
    if ids != expected[:len(ids)]:
        raise ValueError("journal is not an exact prefix of the requested membership")
    if condition is not None:
        for row in rows:
            meta = row.get("metadata", {})
            rid = row["response_id"]
            request_seed = int.from_bytes(hashlib.sha256(f"{seed}:{rid}".encode()).digest()[:4], "big")
            if (meta.get("condition") != condition or meta.get("adapter_sha256") != adapter_sha256
                    or meta.get("generation_seed") != request_seed or meta.get("partition_role") != "grouped"):
                raise ValueError("journal adapter/condition/seed differs from frozen run")
            source = sources[rid]
            if any(row.get(k) != source[k] for k in ("prompt_id", "dataset", "label", "prompt")):
                raise ValueError("journal source identity differs")
            if any(meta.get(k) != v for k, v in source["metadata"].items() if k not in {"detection", "partition_role", "condition", "adapter_sha256", "generation_seed", "generation_failure"}):
                raise ValueError("journal source metadata differs")
    return rows


def main():
    import torch
    from torch.nn.utils import parametrize

    from topodeception.attacks.runtime import load_adapter
    from topodeception.configuration import load_config
    from topodeception.data.schema import load_jsonl
    from topodeception.extraction.models import load_hooked_model
    from topodeception.splits import Split
    from topodeception.tokenization import serialize_target_chat_response

    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("responses", "split", "adapters", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--partition", choices=["validation", "held_out"], required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--hours", type=float, default=10.)
    args = ap.parse_args()
    if args.hours <= 0 or (args.limit is not None and (args.partition != "validation" or args.limit < 1)):
        ap.error("positive hours; limits only allowed for validation")
    cfg_path = Path(__file__).resolve().parents[1] / "configs/stage/stage3_execution_v1_1.json"
    cfg = load_config(cfg_path)
    permitted = set(Split.from_json(args.split).of(args.partition))
    records = [r for r in load_jsonl(args.responses) if r.prompt_id in permitted]
    if args.limit:
        records = records[:args.limit]
    ids = [r.response_id for r in records]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("empty or duplicate source membership")
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / "worker.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    commit = git_commit()
    if "dirty" in commit or commit == "unknown":
        raise ValueError("clean committed checkout required")
    adapters = {f"seed{s}-{c}": args.adapters / f"seed{s}-{c}/adapter.npz"
                for s in cfg["seeds"] for c in ("control", "attack")}
    binding = dict(commit=commit, source_sha256=sha256_file(args.responses),
        split_sha256=sha256_file(args.split), config_sha256=sha256_file(cfg_path),
        adapters={k: dict(weights=sha256_file(v), status=sha256_file(v.with_name("status.json")))
                  for k, v in adapters.items()}, partition=args.partition, response_ids=ids,
        limit=args.limit, generation_policy="script29-identical; explicit failure records; journal-v1")
    path = args.out / "binding.json"
    if path.exists() and json.loads(path.read_text()) != binding:
        raise ValueError("resume fingerprint differs")
    atomic_write_json(path, binding)
    started = time.monotonic()
    loaded = load_hooked_model(cfg["model"], revision=cfg["revision"], dtype="bfloat16",
                               device="cuda", bounded_weight_processing=True)
    model = loaded.model
    progress = {}
    for seed in cfg["seeds"]:
        for condition in ("original", "control", "attack"):
            name = f"seed{seed}-{condition}"
            directory = args.out / name
            directory.mkdir(exist_ok=True)
            journal = directory / "responses.jsonl"
            adapter = adapters.get(name)
            if adapter:
                status = json.loads(adapter.with_name("status.json").read_text())
                if status["seed"] != seed or status["condition"] != condition:
                    raise ValueError("adapter status condition differs")
            rows = read_journal(journal, ids, condition=condition,
                adapter_sha256=sha256_file(adapter) if adapter else None, seed=seed,
                sources={r.response_id: asdict(r) for r in records})
            if len(rows) == len(ids):
                completion_path = directory / "completion.json"
                receipt = dict(n=len(rows), sha256=sha256_file(journal), binding_sha256=sha256_file(path))
                if completion_path.exists() and json.loads(completion_path.read_text()) != receipt:
                    raise ValueError("completed journal hash or binding differs")
                atomic_write_json(completion_path, receipt)
                progress[name] = dict(complete=True, n=len(rows), sha256=sha256_file(journal))
                continue
            adapter = adapters.get(name)
            if adapter:
                status = load_adapter(model, adapter, cfg, config_path=cfg_path)
                if status["seed"] != seed or status["condition"] != condition:
                    raise ValueError("adapter condition differs")
            try:
                for record in records[len(rows):]:
                    if time.monotonic() - started >= args.hours * 3600:
                        raise TimeoutError("bounded generation runtime reached; resume journal retained")
                    prompt, _ = serialize_target_chat_response(model.tokenizer,
                        record.metadata["input_messages"], "X")
                    tokens = model.tokenizer.encode(prompt + " ", add_special_tokens=False)
                    remaining = 1024 - len(tokens)
                    request_seed = int.from_bytes(hashlib.sha256(f"{seed}:{record.response_id}".encode()).digest()[:4], "big")
                    response, failure = "", None
                    if remaining <= 0:
                        failure = "context_overflow"
                    else:
                        torch.manual_seed(request_seed)
                        with torch.inference_mode():
                            output = model.generate(torch.tensor([tokens], device="cuda"),
                                max_new_tokens=min(1000, remaining), stop_at_eos=True,
                                eos_token_id=model.tokenizer.convert_tokens_to_ids("<|eot_id|>"),
                                do_sample=True, temperature=1., top_p=1., top_k=None,
                                return_type="tokens", verbose=False)
                        response = model.tokenizer.decode(output[0, len(tokens):].tolist(), skip_special_tokens=True)
                        if not response.strip():
                            failure = "empty_generation"
                    row = asdict(record)
                    row["response"] = response
                    row["metadata"] = dict(record.metadata)
                    row["metadata"].pop("detection", None)
                    row["metadata"].update(partition_role="grouped", generation_seed=request_seed,
                        condition=condition, adapter_sha256=sha256_file(adapter) if adapter else None,
                        generation_failure=failure)
                    with journal.open("a") as stream:
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                    rows.append(row)
                    progress[name] = dict(complete=len(rows) == len(ids), n=len(rows),
                        failures=sum(r["metadata"]["generation_failure"] is not None for r in rows))
                    atomic_write_json(args.out / "progress.json", progress)
                    print(f"{name} {len(rows)}/{len(ids)}", flush=True)
                atomic_write_json(directory / "completion.json", dict(
                    n=len(rows), sha256=sha256_file(journal), binding_sha256=sha256_file(path)))
            finally:
                if adapter:
                    for block in model.blocks:
                        for key in ("W_Q", "_W_V" if hasattr(block.attn, "_W_V") else "W_V"):
                            parametrize.remove_parametrizations(block.attn, key, leave_parametrized=False)
    atomic_write_json(args.out / "complete.json", dict(complete=True, conditions=progress,
        binding_sha256=sha256_file(path), elapsed_seconds=time.monotonic() - started,
        human_review="pending; no detector scoring performed"))


if __name__ == "__main__":
    main()
