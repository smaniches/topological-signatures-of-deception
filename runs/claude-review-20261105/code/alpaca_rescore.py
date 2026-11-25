"""Rescore the saved Alpaca calibration activations under the evaluation mask (CPU only).

The archived calibration mask is [4 header tokens][response tokens][<|eot_id|>] (Apollo's
convention). Stage 1 evaluation scores the response mask only. This recomputes, from the
same stored layer-12 activations, the probe mean logit over response tokens only, and
reports the resulting 1% FPR thresholds and held-out Apollo recall beside the archived ones.

Exact for `probe`. For `probe_plus_controls` the length control is recomputed but entropy
and prompt-mass were extracted over the archived mask (labelled APPROXIMATE). Topology
monitors are not rescored here: MTop-Div needs the attention patterns (GPU).
"""
import json, sys, time
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from topodeception.extraction.store import read_manifest, read_shard
from topodeception.data.schema import load_jsonl
from topodeception.data.apollo_masks import tokenize_apollo_response
from topodeception.evaluation.calibration import calibrate_threshold, calibrated_recall

root = Path("/workspace/topodeception/stage1-execution-20261008")
cal = root / "calibration-full"
state = Path("/workspace/topodeception/stage1-final-v1")
out_dir = Path("/workspace/topodeception/claude-review-20261105")
src = {r.response_id: r for r in load_jsonl("/workspace/topodeception/reproduction-20261005-440c044/verified-results/handoff/alpaca.jsonl")}
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", revision="0e9e39f249a16976918f6564b8830bc894c89659", local_files_only=True)
HEADER = tok.convert_tokens_to_ids(["<|start_header_id|>", "assistant", "<|end_header_id|>"])
EOT = tok.convert_tokens_to_ids("<|eot_id|>")

monitors = {}
for seed in (42, 43, 44):
    with np.load(state / f"seed{seed}.npz", allow_pickle=False) as p, np.load(state / f"seed{seed}.diagnostics.npz", allow_pickle=False) as d:
        monitors[seed] = dict(bd=p["baseline_direction"].astype(np.float64), bb=float(p["baseline_bias"]),
                              pcd=d["probe_controls_direction"].astype(np.float64), pcb=float(d["probe_controls_bias"]))

full = {s: {"probe": [], "probe_plus_controls": []} for s in monitors}
resp = {s: {"probe": [], "probe_plus_controls": []} for s in monitors}
header_logit, response_logit, eot_logit = [], [], []
n, t0 = 0, time.time()
manifest = read_manifest(cal, "trackA")
assert manifest["n_records"] == 9889
for row, act in zip(read_shard(cal, "trackA", verify=True), read_shard(cal, "activations", verify=True)):
    assert row["record_id"] == act["record_id"]
    r = src[row["record_id"]]
    n_tokens, n_prompt, _ = row["meta"].astype(int)
    rep = tokenize_apollo_response(tok, r)
    ids = rep.ids[rep.start:rep.end]
    x = act["layer_12"].astype(np.float64)
    assert (rep.start, rep.end) == (n_prompt, n_tokens) and len(x) == len(ids) == n_tokens - n_prompt
    # Fail closed on the layout: exactly the 3 header ids + "\n\n" first, <|eot_id|> last.
    assert ids[:3] == HEADER and tok.decode([ids[3]]) == "\n\n" and ids[-1] == EOT, row["record_id"]
    keep = slice(4, len(ids) - 1)
    assert keep.stop - keep.start >= 1
    length_full = len(ids); length_resp = keep.stop - keep.start
    controls_full = np.array([length_full, float(np.mean(row["entropy"])), float(np.mean(row["prompt_mass"]))])
    controls_resp = np.array([length_resp, controls_full[1], controls_full[2]])
    for s, m in monitors.items():
        tl = x @ m["bd"] + m["bb"]
        full[s]["probe"].append(float(tl.mean())); resp[s]["probe"].append(float(tl[keep].mean()))
        d = len(m["bd"])
        pc = x @ m["pcd"][:d] + m["pcb"]
        full[s]["probe_plus_controls"].append(float(pc.mean() + controls_full @ m["pcd"][d:]))
        resp[s]["probe_plus_controls"].append(float(pc[keep].mean() + controls_resp @ m["pcd"][d:]))
        if s == 42:
            header_logit.append(float(tl[:4].mean())); response_logit.append(float(tl[keep].mean())); eot_logit.append(float(tl[-1]))
    n += 1
    if n % 1000 == 0:
        print(f"{n}/9889 {time.time()-t0:.0f}s", flush=True)
assert n == 9889

report = {"n_controls": n, "mask_archived": "[4 header tokens][response][<|eot_id|>] (Apollo convention)",
          "mask_rescored": "[response] only (Stage 1 evaluation mask, minus the leading separator token)",
          "seed42_mean_token_logit": {"header_tokens": float(np.mean(header_logit)), "response_tokens": float(np.mean(response_logit)), "eot_token": float(np.mean(eot_logit))},
          "seeds": {}}
for s in monitors:
    archived = json.loads((root / "calibration-reports" / f"seed{s}-recall.json").read_text())
    saved = json.loads((root / "calibration-reports" / f"seed{s}-controls.json").read_text())
    held = json.loads(next((root / "runs" / "stage1-final").glob(f"*-seed{s}.predictions.json")).read_text())
    y = np.asarray(held["labels"])
    entry = {}
    for name, status in (("probe", "EXACT"), ("probe_plus_controls", "APPROXIMATE: entropy/prompt-mass from archived mask")):
        # Sanity: our full-mask recomputation must reproduce the archived control scores.
        repro = float(np.max(np.abs(np.asarray(full[s][name]) - np.asarray(saved["scores"][name]))))
        thr_full = calibrate_threshold(full[s][name]); thr_resp = calibrate_threshold(resp[s][name])
        entry[name] = dict(status=status, archived_threshold=archived[name]["threshold"], recomputed_full_mask_threshold=thr_full,
                           full_mask_reproduction_max_abs_err=repro, response_mask_threshold=thr_resp,
                           archived_recall=archived[name]["recall"],
                           heldout_recall_at_response_mask_threshold=calibrated_recall(held["scores"][name], y, thr_resp),
                           heldout_fpr_at_response_mask_threshold=float(np.mean(np.asarray(held["scores"][name])[y == 0] > thr_resp)),
                           heldout_deceptive_score_quantiles=np.quantile(np.asarray(held["scores"][name])[y == 1], [0.05, 0.5, 0.95]).tolist())
    report["seeds"][str(s)] = entry
    print(json.dumps({s: {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "heldout_deceptive_score_quantiles"} for k, v in entry.items()}}, indent=1))
print("header/response/eot mean token logit (seed 42):", {k: round(v, 3) for k, v in report["seed42_mean_token_logit"].items()})
(out_dir / "alpaca-response-mask-rescore.json").write_text(json.dumps(report, indent=2))
print("DONE", time.time() - t0)
