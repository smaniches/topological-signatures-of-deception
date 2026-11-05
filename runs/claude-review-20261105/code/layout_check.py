"""Show the Alpaca calibration mask layout with the pinned tokenizer (no model)."""
import itertools, json
from topodeception.extraction.store import read_manifest, read_shard
from topodeception.data.schema import load_jsonl
from topodeception.data.apollo_masks import tokenize_apollo_response
from transformers import AutoTokenizer

root = "/workspace/topodeception/stage1-execution-20261008/calibration-full"
m = read_manifest(root, "trackA")
print("meta:", {k: m["meta"].get(k) for k in ("detection_policy", "boundary_policy", "dataset_role",
      "tokenizer_date_string", "max_tokens", "topology_head_indices", "resolved_tokenizer_commit")})
print("n_records", m["n_records"])
src = list(load_jsonl("/workspace/topodeception/reproduction-20261005-440c044/verified-results/handoff/alpaca.jsonl"))
by = {r.response_id: r for r in src}
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct",
                                    revision="0e9e39f249a16976918f6564b8830bc894c89659", local_files_only=True)
print("tokenizer name_or_path:", tok.name_or_path)
for row, act in itertools.islice(zip(read_shard(root, "trackA", verify=False),
                                     read_shard(root, "activations", verify=False)), 3):
    r = by[row["record_id"]]
    n_tokens, n_prompt, label = row["meta"].astype(int)
    rep = tokenize_apollo_response(tok, r)
    ids, s, e = rep.ids, rep.start, rep.end
    mask = [tok.decode([t]) for t in ids[s:e]]
    print("record", row["record_id"][:48], "meta", (n_tokens, n_prompt, label),
          "act", act["layer_12"].shape, "tokenize s/e/len", (s, e, len(ids)))
    print("  first 6 mask tokens:", mask[:6])
    print("  last 3 mask tokens:", mask[-3:])
    print("  response starts:", repr(r.response[:30]), "detection meta:", r.metadata.get("detection"))
