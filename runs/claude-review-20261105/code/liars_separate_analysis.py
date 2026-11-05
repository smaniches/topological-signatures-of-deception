"""Compare own-label Liars scores under 'separate' (tokens as generated) vs archived 'space' policy."""
import gzip, hashlib, json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

base = Path("/workspace/topodeception/liars-full-20261027/detector-results")
new = Path("/workspace/topodeception/claude-review-20261105/liars-separate-policy")
complete = json.loads((new / "complete.json").read_text()); assert complete["complete"]
assert hashlib.sha256((new / "scores.jsonl").read_bytes()).hexdigest() == complete["scores_sha256"]
old_rows = {r["response_id"]: r for r in map(json.loads, (base / "scores.jsonl").read_text().splitlines())}
new_rows = {r["response_id"]: r for r in map(json.loads, (new / "scores.jsonl").read_text().splitlines())}
assert set(old_rows) == set(new_rows) and len(new_rows) == 993
archived = json.loads((base / "auc-summary.json").read_text())["primary"]["auroc"]
both = [rid for rid in old_rows if not old_rows[rid]["excluded"] and not new_rows[rid]["excluded"]]
only_old = [rid for rid in old_rows if not old_rows[rid]["excluded"] and new_rows[rid]["excluded"]]
only_new = [rid for rid in old_rows if old_rows[rid]["excluded"] and not new_rows[rid]["excluded"]]
reasons = {}
for r in new_rows.values():
    if r["excluded"]:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
y = np.array([old_rows[rid]["label"] for rid in both])
differ = np.array([new_rows[rid]["response_tokens_differ_from_space_policy"] for rid in both])
ntok_old = np.array([old_rows[rid]["n_tokens"] - old_rows[rid]["response_start"] for rid in both])
ntok_new = np.array([new_rows[rid]["n_tokens"] - new_rows[rid]["response_start"] for rid in both])
report = dict(n_scored_both=len(both), n_positive=int(y.sum()), excluded_new_reasons=reasons, only_old=len(only_old), only_new=len(only_new),
              response_tokens_differ_fraction=float(differ.mean()), mean_response_tokens_space=float(ntok_old.mean()), mean_response_tokens_separate=float(ntok_new.mean()),
              seeds={})
print(f"scored under both policies: {len(both)} ({int(y.sum())} positive); tokens differ in {differ.mean():.1%}; mean response tokens {ntok_old.mean():.2f} -> {ntok_new.mean():.2f}; new exclusions {reasons}")
for seed in ("42", "43", "44"):
    report["seeds"][seed] = {}
    for name in ("probe", "probe_plus_topology", "track_a", "controls_only", "probe_plus_controls"):
        o = np.array([old_rows[rid]["scores"][seed][name] for rid in both]); n = np.array([new_rows[rid]["scores"][seed][name] for rid in both])
        auc_o, auc_n = float(roc_auc_score(y, o)), float(roc_auc_score(y, n))
        report["seeds"][seed][name] = dict(archived_auroc_all=archived[seed][name], space_auroc_same_rows=auc_o, separate_auroc=auc_n, delta=auc_n - auc_o,
                                           score_corr=float(np.corrcoef(o, n)[0, 1]), mean_abs_score_change=float(np.mean(np.abs(n - o))))
        if seed == "42":
            print(f"  {name:22s} archived {archived[seed][name]:.4f} | space {auc_o:.4f} -> separate {auc_n:.4f} (delta {auc_n-auc_o:+.4f}; corr {np.corrcoef(o,n)[0,1]:.3f})")
for seed in ("43", "44"):
    print("  seed", seed, {k: round(v["separate_auroc"], 4) for k, v in report["seeds"][seed].items()})
(new.parent / "liars-separate-policy-analysis.json").write_text(json.dumps(report, indent=2))
print("DONE")
