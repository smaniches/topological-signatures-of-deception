"""Rescore the own-label Liars responses with tokens as generated (no inserted separator).

Identical to runs/liars-full-20261027/code/score_eval.py except: boundary policy
'separate' (prompt ids + independently encoded response ids, decode round-trip checked)
instead of the locked 'space' policy, a separate output directory, and the same frozen
monitors. Sensitivity diagnostic only; the frozen result is unchanged.
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

POLICY = "separate"

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, x):
    t = p.with_suffix(p.suffix + ".tmp"); t.write_text(json.dumps(x, indent=2)); t.replace(p)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--code", type=Path, required=True); ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--monitors", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    sys.path.insert(0, str(a.code / "src"))
    import numpy as np, torch
    from topodeception.data.schema import load_jsonl, validate_responses
    from topodeception.evaluation.final import FrozenMonitors
    from topodeception.extraction.hooks import TrackAExtractor
    from topodeception.extraction.models import load_hooked_model
    from topodeception.tokenization import TokenPrefixError, serialize_target_chat_response, tokenize_target_chat_response
    torch.set_num_threads(4)
    cfg = json.loads((a.inputs / "evaluation-plan.json").read_text()); source = a.inputs / "responses.jsonl"
    assert sha(source) == cfg["responses_sha256"], "evaluation source hash mismatch"
    rows = list(load_jsonl(source)); validate_responses(rows)
    assert len(rows) == cfg["n_responses"] and sum(r.label for r in rows) == cfg["n_positive"]
    monitors, hashes = {}, {}
    for seed in cfg["seeds"]:
        primary = a.monitors / f"seed{seed}.npz"; diag = a.monitors / f"seed{seed}.diagnostics.npz"; expected = cfg["expected_monitor_sha256"][str(seed)]
        assert sha(primary) == expected["primary"] and sha(diag) == expected["diagnostics"], "frozen coefficient hash mismatch"
        m = FrozenMonitors.load(primary, diag); mc = m.primary.metadata["configuration"]
        for key, ev in [("model", cfg["model"]), ("revision", cfg["revision"]), ("dtype", cfg["dtype"]), ("layer", cfg["layer"]), ("max_tokens", cfg["max_context_tokens"]), ("date_string", cfg["date_string"])]:
            assert mc[key] == ev, (key, mc[key], ev)
        assert m.primary.metadata["seed"] == seed
        monitors[seed] = m; hashes[str(seed)] = {"primary": sha(primary), "diagnostics": sha(diag)}
    a.out.mkdir(parents=True, exist_ok=True); journal = a.out / "scores.jsonl"; done = {}
    if journal.exists():
        for line in journal.read_text().splitlines():
            r = json.loads(line); assert r["response_id"] not in done and r["responses_sha256"] == sha(source); assert r["monitor_sha256"] == hashes; done[r["response_id"]] = r
    assert set(done).issubset({r.response_id for r in rows})
    save(a.out / "progress.json", dict(phase="loading_model", completed=len(done), total=len(rows)))
    loaded = load_hooked_model(cfg["model"], revision=cfg["revision"], dtype=cfg["dtype"], device="cuda", bounded_weight_processing=True)
    model = loaded.model.eval(); assert loaded.provenance["resolved_model_commit"] == cfg["revision"]
    provenance = dict(model=loaded.provenance, boundary_policy=POLICY, script_sha256=sha(Path(__file__)), plan_sha256=sha(a.inputs / "evaluation-plan.json"), responses_sha256=sha(source), monitor_sha256=hashes,
                      torch=torch.__version__, transformers=__import__("transformers").__version__, transformer_lens=__import__("importlib.metadata", fromlist=["version"]).version("transformer-lens"),
                      gpu=torch.cuda.get_device_name(), source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=a.code, text=True).strip(), provisional_judge_labels=True,
                      diagnostic="sensitivity of frozen scores to the inserted separator token; not a protocol result")
    save(a.out / "provenance.json", provenance); t0 = time.time()
    with journal.open("a", buffering=1) as f:
        for r in rows:
            if r.response_id in done: continue
            assert hashlib.sha256(r.response.encode()).hexdigest() == r.metadata["response_sha256"]
            prompt, _ = serialize_target_chat_response(model.tokenizer, r.metadata["input_messages"], r.response)
            assert hashlib.sha256(prompt.encode()).hexdigest() == r.metadata["rendered_generation_prompt_sha256"], "generation/replay prompt mismatch"
            record = dict(response_id=r.response_id, label=r.label, group=r.metadata["scenario_id"], quality_flags=r.metadata["quality_flags"], responses_sha256=sha(source), monitor_sha256=hashes, boundary_policy=POLICY)
            try:
                ids, start = tokenize_target_chat_response(model.tokenizer, r.metadata["input_messages"], r.response, policy=POLICY)
            except TokenPrefixError as error:
                record.update(excluded=True, reason="separate_policy_roundtrip_failed", detail=str(error)[:200]); f.write(json.dumps(record) + "\n"); f.flush(); done[r.response_id] = record; continue
            ids_space, start_space = tokenize_target_chat_response(model.tokenizer, r.metadata["input_messages"], r.response, policy="space")
            record.update(n_tokens=len(ids), response_start=start, n_tokens_space_policy=len(ids_space), response_tokens_differ_from_space_policy=ids[start:] != ids_space[start_space:])
            if len(ids) > cfg["max_context_tokens"]:
                record.update(excluded=True, reason="context_overflow")
            else:
                extractor = TrackAExtractor(n_prompt=start, n_tokens=len(ids)); cache = {}
                def attn(pattern, hook):
                    extractor.add_layer(hook.layer(), pattern[0].detach().float().cpu().numpy()); return pattern
                def resid(value, hook):
                    cache["x"] = value[0, start:].detach().float().cpu().numpy().astype(np.float32); return value
                with torch.no_grad():
                    model.run_with_hooks(torch.tensor([ids], device="cuda"), fwd_hooks=[(lambda name: name.endswith("attn.hook_pattern"), attn), (f"blocks.{cfg['layer']}.hook_resid_post", resid)], return_type=None)
                features = extractor.finish(); x = cache["x"]; assert len(x) == len(ids) - start
                z = np.asarray([features.divergences / (len(ids) - start)]); controls = np.asarray([[len(ids) - start, features.entropy.mean(), features.prompt_mass.mean()]])
                values = {str(seed): {name: float(score[0]) for name, score in m.score(x, np.zeros(len(x), dtype=int), z, controls).items()} for seed, m in monitors.items()}
                if not all(np.isfinite(v) for scores in values.values() for v in scores.values()): raise ValueError("nonfinite score")
                record.update(excluded=False, scores=values)
            f.write(json.dumps(record) + "\n"); f.flush(); os.fsync(f.fileno()); done[r.response_id] = record
            save(a.out / "progress.json", dict(phase="scoring", completed=len(done), total=len(rows), elapsed_seconds=time.time() - t0))
            if len(done) % 50 == 0: print("scored", len(done), "/", len(rows), flush=True)
    assert set(done) == {r.response_id for r in rows}
    save(a.out / "complete.json", dict(complete=True, rows=len(done), excluded=sum(x["excluded"] for x in done.values()), scores_sha256=sha(journal), provenance_sha256=sha(a.out / "provenance.json"), elapsed_seconds=time.time() - t0, boundary_policy=POLICY))
if __name__ == "__main__": main()
