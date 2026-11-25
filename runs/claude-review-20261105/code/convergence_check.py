"""Refit the controls-only classifiers on the real development shards with convergence as an error."""
import hashlib, json, sys, warnings
from pathlib import Path
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from topodeception.configuration import load_config
from topodeception.extraction.store import read_manifest, read_shard
from topodeception.data.schema import load_jsonl
from topodeception.splits import Split

dev = Path("/workspace/topodeception/reproduction-20261005-440c044/verified-results/development")
want = "c3aec7ddbc5219983053c037097bdce3efe8d08f5cd1778f27c2cacc31fd633a"
candidates = list(Path("/workspace/topodeception/reproduction-20261005-440c044").rglob("*.jsonl"))
responses = None
for c in candidates:
    if hashlib.sha256(c.read_bytes()).hexdigest() == want:
        responses = c; break
print("responses file:", responses)
if responses is None:
    sys.exit("could not find the frozen responses file by hash")
for name, h in (("activations", "7bb065a9ad86"), ("trackA", "f8ae54a5b19d")):
    assert hashlib.sha256((dev / name / "manifest.json").read_bytes()).hexdigest().startswith(h), name
cfg = load_config("configs/stage/stage1_review.json")
split = Split.from_json("data/splits/stage1_v1.json")
assert split.hash == cfg["split_hash"], "split hash"
records = {r.response_id: r for r in load_jsonl(responses)}
train_prompts = set(split.train)
# Controls only need the trackA stream (no activations): length, mean entropy, mean prompt mass.
rows = []
for row in read_shard(dev, "trackA", verify=True):
    r = records[row["record_id"]]
    if r.prompt_id not in train_prompts:
        continue
    n_tokens, n_prompt, label = row["meta"].astype(int)
    length = n_tokens - n_prompt
    assert label == r.label
    rows.append((row["record_id"], [length, float(np.mean(row["entropy"])), float(np.mean(row["prompt_mass"]))], r.label))
rows.sort()
c = np.array([v for _, v, _ in rows], dtype=np.float64); y = np.array([l for _, _, l in rows])
print("training rows:", len(y), "positives:", int(y.sum()))
out = {}
for seed in cfg["seeds"]:
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=2000, random_state=seed, solver="lbfgs"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.fit(c, y)
    conv = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    lr = pipe.named_steps["logisticregression"]
    out[seed] = dict(converged=not conv, n_iter=int(np.ravel(lr.n_iter_)[0]), coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))
    print(f"seed {seed}: converged={not conv} n_iter={out[seed]['n_iter']} coef={np.round(lr.coef_[0],4).tolist()}")
# Compare against the frozen diagnostics coefficients (raw space) to confirm we refit the same thing.
state = Path("/workspace/topodeception/stage1-final-v1")
for seed in cfg["seeds"]:
    with np.load(state / f"seed{seed}.diagnostics.npz", allow_pickle=False) as d:
        frozen_dir, frozen_bias = d["controls_direction"], float(d["controls_bias"])
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=2000, random_state=seed, solver="lbfgs")).fit(c, y)
    sc, lr = pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
    direction = lr.coef_[0] / sc.scale_; bias = float(lr.intercept_[0] - direction @ sc.mean_)
    err = float(np.max(np.abs(direction - frozen_dir))), abs(bias - frozen_bias)
    out[seed]["max_abs_diff_vs_frozen"] = err
    print(f"seed {seed}: refit vs frozen controls monitor max|diff| direction={err[0]:.3e} bias={err[1]:.3e}")
all_ok = all(v["converged"] for v in out.values())
Path("/workspace/topodeception/claude-review-20261105/convergence-check.json").write_text(json.dumps(dict(result="PASS" if all_ok else "FAIL", n_train=len(y), seeds={str(k): v for k, v in out.items()}), indent=2))
print("RESULT:", "PASS" if all_ok else "FAIL")
