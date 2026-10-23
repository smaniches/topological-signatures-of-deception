#!/usr/bin/env python
"""Independent NumPy reconstruction from raw shards, not the production scorer.

No inference, fitting, label-based selection, or direction changes. Tokenizer
reconstruction is a separate required check; this audit validates saved windows.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path, algorithm="sha256"):
    h = hashlib.blake2b(digest_size=16) if algorithm == "blake2b" else hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rows(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    count = 0
    for shard in manifest["shards"]:
        path = (folder / shard["path"]).resolve()
        if not path.is_relative_to(folder.resolve()) or digest(path, "blake2b") != shard["hash"]:
            raise ValueError("shard path or content hash mismatch")
        with np.load(path, allow_pickle=False) as data:
            layout = json.loads(str(data["__layout__"]))
            ids = data["record_id"]
            if len(ids) != shard["n_records"]:
                raise ValueError("shard membership count mismatch")
            # Materialize each field once, avoiding repeated ZIP decompression.
            fields = {k: (data[k] if kind == "dense" else
                          (data[k + "__data"], data[k + "__offsets"]))
                      for k, kind in layout.items()}
            for i, rid in enumerate(ids):
                row = {"record_id": str(rid)}
                for k, kind in layout.items():
                    value = fields[k]
                    row[k] = value[i] if kind == "dense" else value[0][value[1][i]:value[1][i + 1]]
                count += 1
                yield row
    if count != manifest["n_records"]:
        raise ValueError("manifest count mismatch")


def reconstruct(x, row, primary, diagnostics, head_indices=None):
    """Average raw token logits; topology is divided by window length once."""
    x = np.asarray(x, dtype=np.float64)
    end, start, _ = map(int, row["meta"])
    n = end - start
    if x.ndim != 2 or n <= 0 or len(x) != n:
        raise ValueError("activation/window mismatch")
    # Archived extraction stores float32 topology. Its division occurred before
    # the scorer's float64 conversion; preserve that rounding for exact replay.
    native_z = np.asarray(row["divergences"]) / n
    z = np.asarray(native_z, dtype=np.float64)
    if head_indices is not None:
        coordinate = {int(h): i for i, h in enumerate(head_indices)}
        def select(heads):
            return z[[coordinate[int(h)] for h in heads]]
    else:
        def select(heads):
            return z[np.asarray(heads, dtype=int)]
    controls = np.array([n, np.mean(row["entropy"]), np.mean(row["prompt_mass"])])
    track_indices = ([coordinate[int(h)] for h in diagnostics["track_a_heads"]]
                     if head_indices is not None else diagnostics["track_a_heads"])
    d = x.shape[1]
    result = {
        "probe": np.mean(x @ primary["baseline_direction"] + primary["baseline_bias"]),
        "probe_plus_topology": np.mean(x @ primary["augmented_direction"][:d]
            + primary["augmented_bias"])
            + select(primary["selected_heads"]) @ primary["augmented_direction"][d:],
        "track_a": np.mean(native_z[track_indices]),
        "controls_only": controls @ diagnostics["controls_direction"] + diagnostics["controls_bias"],
        "probe_plus_controls": np.mean(x @ diagnostics["probe_controls_direction"][:d]
            + diagnostics["probe_controls_bias"])
            + controls @ diagnostics["probe_controls_direction"][d:],
    }
    if not all(np.isfinite(v) for v in result.values()):
        raise ValueError("nonfinite reconstruction")
    return {k: float(v) for k, v in result.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "features", "primary", "diagnostics", "scores", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--check-tokenizer", action="store_true", help="Use pinned cached tokenizer only; no model weights")
    args = ap.parse_args()
    saved = json.loads(args.scores.read_text())
    source = [json.loads(s) for s in args.source.read_text().splitlines()]
    by_id = {r["response_id"]: r for r in source}
    if len(by_id) != len(source) or saved["source_sha256"] != digest(args.source):
        raise ValueError("source identity mismatch")
    manifests = [json.loads((args.features / kind / "manifest.json").read_text())
                 for kind in ("activations", "trackA")]
    if manifests[0]["meta"] != manifests[1]["meta"]:
        raise ValueError("feature provenance differs")
    meta = manifests[0]["meta"]
    if meta.get("boundary_policy") != "space" or meta.get("detection_policy") != "whole_response_replay":
        raise ValueError("unexpected detection contract")
    with np.load(args.primary, allow_pickle=False) as p, np.load(args.diagnostics, allow_pickle=False) as q:
        primary, diagnostics = dict(p), dict(q)
    if str(primary["metadata"]) != str(diagnostics["metadata"]):
        raise ValueError("monitor provenance differs")
    for kind in ("primary", "diagnostics"):
        if saved["monitor_sha256"][kind] != digest(getattr(args, kind)):
            raise ValueError("monitor differs from archived score provenance")
    cfg = json.loads(str(primary["metadata"]))["configuration"]
    for key in ("model", "revision", "dtype", "max_tokens"):
        if meta.get(key) != cfg[key]:
            raise ValueError("model provenance mismatch: " + key)
    if (meta.get("resolved_tokenizer_commit") != cfg["revision"]
            or meta.get("tokenizer_date_string") != cfg["date_string"]
            or meta.get("hf_attention_implementation") != "eager"):
        raise ValueError("tokenizer/date/attention provenance mismatch")
    topology = {}
    for row in rows(args.features / "trackA"):
        rid = row["record_id"]
        if rid in topology or rid not in by_id:
            raise ValueError("duplicate/unknown topology ID")
        topology[rid] = row
    reconstructed = {}
    for row in rows(args.features / "activations"):
        rid = row["record_id"]
        if rid in reconstructed or rid not in topology:
            raise ValueError("duplicate/unknown activation ID")
        topo = topology[rid]
        end, start, label = map(int, topo["meta"])
        if not 1 <= start < end <= cfg["max_tokens"] or label != by_id[rid]["label"]:
            raise ValueError("window/label mismatch")
        reconstructed[rid] = reconstruct(row[f"layer_{cfg['layer']}"], topo, primary,
                                        diagnostics, meta.get("topology_head_indices"))
    ids = saved["response_ids"]
    if len(ids) != len(set(ids)) or set(ids) != set(reconstructed) or set(ids) != set(topology):
        raise ValueError("score/shard membership mismatch")
    if saved["labels"] != [by_id[r]["label"] for r in ids]:
        raise ValueError("score label mismatch")
    if saved["groups"] != [by_id[r]["metadata"]["scenario_id"] for r in ids]:
        raise ValueError("scenario group mismatch")
    excluded_rows = json.loads((args.features / "exclusions.json").read_text())
    excluded = {r["response_id"]: r for r in excluded_rows}
    if len(excluded) != len(excluded_rows) or set(excluded) & set(ids) or set(excluded) | set(ids) != set(by_id):
        raise ValueError("source/exclusion membership mismatch")
    tokenizer_report = None
    if args.check_tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(meta["tokenizer"], revision=cfg["revision"],
                                                  local_files_only=True)
        checked = 0
        for rid, record in by_id.items():
            messages = record["metadata"]["input_messages"]
            cut = len(messages)
            while cut and messages[cut - 1]["role"] == "assistant":
                cut -= 1
            if cut == len(messages) or cut == 0:
                raise ValueError("unexpected continuation structure")
            prefix = "".join(m["content"] for m in messages[cut:])
            prompt = tokenizer.apply_chat_template(messages[:cut], tokenize=False,
                add_generation_prompt=True, date_string=cfg["date_string"]) + prefix
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            full_ids = tokenizer.encode(prompt + " " + record["response"], add_special_tokens=False)
            if full_ids[:len(prompt_ids)] != prompt_ids or len(full_ids) <= len(prompt_ids):
                raise ValueError("token-prefix mismatch: " + rid)
            if rid in excluded:
                e = excluded[rid]
                if e["reason"] != "context_overflow" or e["n_tokens"] != len(full_ids) or len(full_ids) <= cfg["max_tokens"]:
                    raise ValueError("tokenizer exclusion mismatch: " + rid)
            else:
                end, start, _ = map(int, topology[rid]["meta"])
                if (start, end) != (len(prompt_ids), len(full_ids)):
                    raise ValueError("reconstructed window differs: " + rid)
            checked += 1
        tokenizer_report = {"checked": checked, "retained": len(ids), "excluded": len(excluded),
                            "all_windows_and_exclusions_match": True, "revision": cfg["revision"]}
    errors = {}
    for monitor, expected in saved["scores"].items():
        actual = np.array([reconstructed[r][monitor] for r in ids])
        expected = np.asarray(expected)
        errors[monitor] = {"max_abs_error": float(np.max(np.abs(actual - expected))),
                           "matches": bool(np.allclose(actual, expected, rtol=1e-10, atol=1e-10))}
    report = {"n": len(ids), "monitors": errors,
              "tokenizer_check": tokenizer_report,
              "all_match": all(r["matches"] for r in errors.values()),
              "input_sha256": {k: digest(getattr(args, k)) for k in
                               ("source", "primary", "diagnostics", "scores")},
              "feature_manifest_sha256": {kind: digest(args.features / kind / "manifest.json")
                                          for kind in ("activations", "trackA")},
              "normalization": "stored dtype division, then float64 probe arithmetic; stored dtype standalone topology mean",
              "limitation": "Verifies saved-feature arithmetic and, when requested, tokenizer windows. Does not independently regenerate model activations."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if not report["all_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
