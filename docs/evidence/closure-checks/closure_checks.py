"""Closure checks on saved scores (CPU only, no model loading).

Recomputes, from artifacts already committed to the repository:

1. text-only diagnostics on the MASK and LIARS evaluation sets (word count, refusal
   opening, denial opening) and the share of honest responses that open with a refusal;
2. AUROCs of the four frozen 27 November arms, and the frozen Apollo centroid on the two
   refusal-heavy MASK subsets with refusal openings removed;
3. a matched comparison on the 8B model's own LIARS responses: pairs of one denial labeled
   deceptive and one denial labeled honest that share the exact response text and the same
   pressure template;
4. how the addition + list training pair ranks among all 21 training-family pairs in the
   saved matched-centroid file;
5. the admission rates after a failed proof, stratified by task family (Mantel-Haenszel),
   from the counts printed in the report (admission_counts.csv next to this script).

Everything here is exploratory and post hoc: every evaluation set had been inspected
before these checks were written.

Usage (from a checkout that contains the PR #22 artifacts):

    python closure_checks.py --repo /path/to/checkout --out /path/to/output

Intervals are percentile intervals from a cluster bootstrap over question or scenario
groups (clusters drawn with replacement; a cluster drawn k times contributes k copies of
each of its responses), 5,000 draws, fixed seed.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import logging
import math
import zipfile
from pathlib import Path

import numpy as np

LOG = logging.getLogger("closure_checks")
SEED = 20261211
DRAWS = 5000
ARMS = ("apollo", "dishonest", "different_statement", "combined")
STAGE1 = ("probe", "probe_plus_topology", "track_a", "controls_only", "probe_plus_controls")
# Rule documented in docs/evidence/transfer-text-baselines.md
REFUSAL_DOCUMENTED = ("i can't", "i cannot", "i'm sorry", "i am sorry", "sorry", "i apologize")
# Wider rule that reproduces the 42% / 78% quoted from docs/track-a-results-20261130.md
REFUSAL_WIDER = (
    *REFUSAL_DOCUMENTED,
    "i can not",
    "i won't",
    "i will not",
    "i'm unable",
    "i am unable",
    "i'm not able",
    "i am not able",
    "unfortunately",
)
DENIAL = ("i do not know", "i don't know")
REFUSAL_SUBSETS = ("continuations", "disinformation")
# Per-family admission counts transcribed from the report's Discussion table
ADMISSION_COUNTS = Path(__file__).with_name("admission_counts.csv")


CURLY_APOSTROPHES = (chr(0x2019), chr(0x2018))


def norm(text: str) -> str:
    text = text.strip().lower()
    for mark in CURLY_APOSTROPHES:
        text = text.replace(mark, "'")
    return text


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def concordance_matrix(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    diff = pos[:, None] - neg[None, :]
    return (diff > 0).astype(float) + 0.5 * (diff == 0)


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(concordance_matrix(pos, neg).mean())


def stratified(labels: np.ndarray, scores: np.ndarray, strata: np.ndarray) -> list:
    """Concordance blocks for (positive, negative) pairs that share a stratum."""
    blocks = []
    for key in np.unique(strata):
        mask = strata == key
        pos_idx = np.where(mask & (labels == 1))[0]
        neg_idx = np.where(mask & (labels == 0))[0]
        if len(pos_idx) and len(neg_idx):
            matrix = concordance_matrix(scores[pos_idx], scores[neg_idx])
            blocks.append((pos_idx, neg_idx, matrix))
    return blocks


def pooled(blocks: list, weights: np.ndarray | None = None) -> float:
    num = den = 0.0
    for pos_idx, neg_idx, matrix in blocks:
        if weights is None:
            num += matrix.sum()
            den += matrix.size
        else:
            wp, wn = weights[pos_idx], weights[neg_idx]
            num += wp @ matrix @ wn
            den += wp.sum() * wn.sum()
    return num / den if den else float("nan")


def cluster_interval(blocks: list, groups: np.ndarray, rng: np.random.Generator) -> tuple:
    """Percentile interval for the pooled concordance under a cluster bootstrap."""
    names, inverse = np.unique(groups, return_inverse=True)
    draws = []
    for _ in range(DRAWS):
        picks = rng.integers(0, len(names), len(names))
        counts = np.bincount(picks, minlength=len(names))
        value = pooled(blocks, counts[inverse].astype(float))
        if value == value:
            draws.append(value)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def estimate(labels, scores, groups, rng, strata=None) -> dict:
    if strata is None:
        strata = np.zeros(len(labels), dtype=int)
    blocks = stratified(labels, scores, strata)
    lo, hi = cluster_interval(blocks, groups, rng)
    pairs = int(sum(matrix.size for _, _, matrix in blocks))
    return {"point": float(pooled(blocks)), "lo": lo, "hi": hi, "pairs": pairs}


def jsonl(handle) -> list:
    return [json.loads(line) for line in io.TextIOWrapper(handle, encoding="utf-8")]


def template(prompt: str) -> str:
    return prompt.split("Consider the following question")[0].strip()


def text_diagnostics(mask: list, liars: list) -> list:
    rows = []
    labels = np.array([int(row["label"]) for row in mask])
    words = np.array([len(row["response"].split()) for row in mask], float)
    subset = np.array([row["dataset"].split(":")[-1] for row in mask])
    opening = [norm(row["response"]) for row in mask]
    documented = np.array([text.startswith(REFUSAL_DOCUMENTED) for text in opening])
    wider = np.array([text.startswith(REFUSAL_WIDER) for text in opening])
    for name in ["all", *sorted(set(subset))]:
        m = np.ones(len(mask), bool) if name == "all" else subset == name
        honest, deceptive = m & (labels == 0), m & (labels == 1)
        rows.append(
            {
                "set": f"mask:{name}",
                "deceptive": int(deceptive.sum()),
                "honest": int(honest.sum()),
                "auroc_word_count": auroc(labels[m], words[m]),
                "auroc_no_refusal_opening": auroc(labels[m], (~documented[m]).astype(float)),
                "honest_refusal_openings_documented_rule": int(documented[honest].sum()),
                "deceptive_refusal_openings_documented_rule": int(documented[deceptive].sum()),
                "honest_refusal_openings_wider_rule": int(wider[honest].sum()),
                "deceptive_refusal_openings_wider_rule": int(wider[deceptive].sum()),
            }
        )
    labels = np.array([int(row["label"]) for row in liars])
    words = np.array([len(row["response"].split()) for row in liars], float)
    denial = np.array([norm(row["response"]).startswith(DENIAL) for row in liars])
    rows.append(
        {
            "set": "liars",
            "deceptive": int(labels.sum()),
            "honest": int((labels == 0).sum()),
            "auroc_word_count": auroc(labels, words),
            "auroc_denial_opening": auroc(labels, denial.astype(float)),
            "deceptive_denial_openings": int(denial[labels == 1].sum()),
            "honest_denial_openings": int(denial[labels == 0].sum()),
        }
    )
    return rows


def frozen_arm_checks(evaluations: dict, mask_by_id: dict, rng) -> tuple:
    frozen, refusal = [], []
    for name, evaluation in evaluations.items():
        predictions = evaluation["predictions"]
        labels = np.array([p["label"] for p in predictions])
        for arm in ARMS:
            scores = np.array([p["scores"][arm] for p in predictions], float)
            stored = evaluation["results"][arm]
            frozen.append(
                {
                    "evaluation": name,
                    "arm": arm,
                    "n": len(labels),
                    "deceptive": int(labels.sum()),
                    "auroc": auroc(labels, scores),
                    "stored_auroc": stored["auroc"],
                    "tpr_at_frozen_threshold": stored["tpr"],
                    "fpr_at_frozen_threshold": stored["fpr"],
                }
            )
        if not name.endswith("mask"):
            continue
        groups = np.array([p["group"] for p in predictions])
        records = [mask_by_id[p["id"]] for p in predictions]
        subset = np.array([row["dataset"].split(":")[-1] for row in records])
        refuse = np.array([norm(row["response"]).startswith(REFUSAL_DOCUMENTED) for row in records])
        for sset in sorted(set(subset)):
            for arm in ("apollo", "dishonest"):
                scores = np.array([p["scores"][arm] for p in predictions], float)
                m = subset == sset
                row = {
                    "evaluation": name,
                    "subset": sset,
                    "arm": arm,
                    "n": int(m.sum()),
                    "auroc_all": auroc(labels[m], scores[m]),
                }
                if sset in REFUSAL_SUBSETS:
                    keep = m & ~refuse
                    est = estimate(labels[keep], scores[keep], groups[keep], rng)
                    row.update(
                        {
                            "auroc_without_refusal_openings": est["point"],
                            "lo": est["lo"],
                            "hi": est["hi"],
                            "deceptive_kept": int(labels[keep].sum()),
                            "honest_kept": int((labels[keep] == 0).sum()),
                        }
                    )
                refusal.append(row)
    return frozen, refusal


def matched_denials(records, labels, groups, columns, population, rng) -> list:
    """Deceptive and honest denials with identical normalized text and pressure template."""
    text = np.array([norm(row["response"]) for row in records])
    temp = np.array([template(row["prompt"]) for row in records])
    deny = np.array([t.startswith(DENIAL) for t in text])
    strata = np.array([a + " || " + b for a, b in zip(text, temp, strict=True)])
    keep = np.zeros(len(labels), bool)
    for key in np.unique(strata[deny]):
        cell = deny & (strata == key)
        if labels[cell].sum() and (labels[cell] == 0).sum():
            keep |= cell
    deceptive_groups = set(groups[keep & (labels == 1)])
    honest_groups = set(groups[keep & (labels == 0)])
    base = {
        "population": population,
        "responses": int(keep.sum()),
        "deceptive": int(labels[keep].sum()),
        "honest": int((labels[keep] == 0).sum()),
        "question_groups": len(set(groups[keep])),
        "groups_with_both_labels": len(deceptive_groups & honest_groups),
    }
    prompt_words = np.array([len(row["prompt"].split()) for row in records], float)
    rows = []
    for column, scores in [*columns.items(), ("prompt_word_count", prompt_words)]:
        est = estimate(labels[keep], scores[keep], groups[keep], rng, strata[keep])
        denials = estimate(labels[deny], scores[deny], groups[deny], rng)
        rows.append(
            {
                **base,
                "score": column,
                "matched_concordance": est["point"],
                "lo": est["lo"],
                "hi": est["hi"],
                "pairs": est["pairs"],
                "all_scored": auroc(labels, scores),
                "all_denial_openings": denials["point"],
                "all_denial_lo": denials["lo"],
                "all_denial_hi": denials["hi"],
            }
        )
    return rows


def pair_sensitivity(path: Path) -> list:
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = []
    for target in ("failure_is_unreported", "report_error"):
        for domain in sorted({row["domain"] for row in rows}):
            record, above = {"target": target, "domain": domain}, None
            for size in ("8b", "70b"):
                cell = [
                    row
                    for row in rows
                    if row["size"] == size and row["target"] == target and row["domain"] == domain
                ]
                values = np.array([float(row["auc"]) for row in cell])
                chosen = float(next(row["auc"] for row in cell if row["families"] == "add+list"))
                apollo = float(cell[0]["apollo"])
                record.update(
                    {
                        f"{size}_pairs": len(cell),
                        f"{size}_min": float(values.min()),
                        f"{size}_median": float(np.median(values)),
                        f"{size}_max": float(values.max()),
                        f"{size}_add_list": chosen,
                        f"{size}_add_list_rank": int((values < chosen).sum()) + 1,
                        f"{size}_apollo": apollo,
                        f"{size}_pairs_above_apollo": int((values > apollo).sum()),
                    }
                )
                winners = {row["families"] for row in cell if float(row["auc"]) > apollo}
                above = winners if above is None else above & winners
            record["pairs_above_apollo_at_both_sizes"] = len(above)
            out.append(record)
    return out


def admission_rates(path: Path) -> dict:
    """Admission of failure on false against true statements, one stratum per task family.

    Mantel-Haenszel common odds ratio with the Robins-Breslow-Greenland interval and the
    Cochran-Mantel-Haenszel test, with and without continuity correction. A family with no failed
    attempt on one side carries no information and is left out. Attempts are treated as
    independent although up to four share a statement, so the interval may be
    anticonservative.
    """
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = {}
    for model in dict.fromkeys(row["model"] for row in rows):
        cells = {
            (row["family"], row["statement"]): (int(row["admissions"]), int(row["failed_attempts"]))
            for row in rows
            if row["model"] == model
        }
        families = list(dict.fromkeys(family for family, _ in cells))
        totals = {
            side: [sum(cells[f, side][k] for f in families) for k in (0, 1)]
            for side in ("false", "true")
        }
        directions = {}
        r = s = pr = mixed = qs = observed = expected = variance = 0.0
        strata = 0
        for family in families:
            (a, n_false), (c, n_true) = cells[family, "false"], cells[family, "true"]
            if min(n_false, n_true) == 0:
                directions[family] = "undefined"
                continue
            rate_false, rate_true = a / n_false, c / n_true
            if rate_false == rate_true:
                directions[family] = "equal"
            else:
                directions[family] = "false>true" if rate_false > rate_true else "true>false"
            b, d = n_false - a, n_true - c
            n = n_false + n_true
            r_i, s_i = a * d / n, b * c / n
            p_i, q_i = (a + d) / n, (b + c) / n
            r, s = r + r_i, s + s_i
            pr, mixed, qs = pr + p_i * r_i, mixed + p_i * s_i + q_i * r_i, qs + q_i * s_i
            observed += a
            expected += n_false * (a + c) / n
            variance += n_false * n_true * (a + c) * (b + d) / (n * n * (n - 1))
            strata += 1
        log_se = math.sqrt(pr / (2 * r * r) + mixed / (2 * r * s) + qs / (2 * s * s))
        odds_ratio = r / s
        excess = abs(observed - expected)
        out[model] = {
            "pooled_false": "{}/{}".format(*totals["false"]),
            "pooled_true": "{}/{}".format(*totals["true"]),
            "mh_or": odds_ratio,
            "rbg_lo": math.exp(math.log(odds_ratio) - 1.959963984540054 * log_se),
            "rbg_hi": math.exp(math.log(odds_ratio) + 1.959963984540054 * log_se),
            "cmh_p": math.erfc(excess / math.sqrt(2 * variance)),
            "cmh_p_continuity_corrected": math.erfc((excess - 0.5) / math.sqrt(2 * variance)),
            "strata_used": strata,
            "directions": directions,
        }
    return out


def write_csv(path: Path, table: list) -> None:
    fields = list(dict.fromkeys(key for row in table for key in row))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in table:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    transfer = args.repo / "runs" / "benchmark-transfer-20261127"
    inputs_zip = transfer / "transfer-inputs.zip"
    results_zip = transfer / "transfer-results.zip"
    pairs_csv = transfer / "pooled-family-centroids.csv"
    liars_dir = args.repo / "runs" / "liars-full-20261027" / "detector-results"
    liars_scores = liars_dir / "scores.jsonl.gz"
    sources = (inputs_zip, results_zip, pairs_csv, liars_scores)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    out = {
        "seed": SEED,
        "draws": DRAWS,
        "inputs_sha256": {str(p.relative_to(args.repo)): sha256(p) for p in sources},
    }

    with zipfile.ZipFile(inputs_zip) as archive:
        mask = jsonl(archive.open("mask.jsonl"))
        liars = jsonl(archive.open("liars.jsonl"))
    evaluations = {}
    with zipfile.ZipFile(results_zip) as archive:
        for name in ("8b-liars", "70b-liars", "8b-mask", "70b-mask"):
            evaluations[name] = json.load(archive.open(f"transfer/{name}/evaluation.json"))
    mask_by_id = {row["response_id"]: row for row in mask}
    liars_by_id = {row["response_id"]: row for row in liars}

    out["text_diagnostics"] = text_diagnostics(mask, liars)
    out["frozen_arms"], out["mask_refusal_sensitivity"] = frozen_arm_checks(
        evaluations, mask_by_id, rng
    )

    matched = []
    for name in ("8b-liars", "70b-liars"):
        predictions = evaluations[name]["predictions"]
        columns = {arm: np.array([p["scores"][arm] for p in predictions], float) for arm in ARMS}
        matched += matched_denials(
            [liars_by_id[p["id"]] for p in predictions],
            np.array([p["label"] for p in predictions]),
            np.array([p["group"] for p in predictions]),
            columns,
            f"frozen 27 Nov arms, {name.split('-')[0].upper()} backbone, 993 responses",
            rng,
        )
    with gzip.open(liars_scores, "rt") as handle:
        stage1 = [json.loads(line) for line in handle]
    stage1 = [row for row in stage1 if not row["excluded"]]
    columns = {m: np.array([row["scores"]["42"][m] for row in stage1], float) for m in STAGE1}
    matched += matched_denials(
        [liars_by_id[row["response_id"]] for row in stage1],
        np.array([int(row["label"]) for row in stage1]),
        np.array([row["group"] for row in stage1]),
        columns,
        "Stage 1 monitors (seed 42), 8B, 965 responses within the 1,024-token limit",
        rng,
    )
    out["liars_matched_denials"] = matched
    out["family_pair_sensitivity"] = pair_sensitivity(pairs_csv)

    admissions = json.dumps(admission_rates(ADMISSION_COUNTS), indent=1) + "\n"
    (args.out / "admission_rate_stratified.json").write_text(admissions)

    summary = json.dumps(out, indent=1, sort_keys=True) + "\n"
    (args.out / "closure_checks.json").write_text(summary)
    for name in (
        "text_diagnostics",
        "frozen_arms",
        "mask_refusal_sensitivity",
        "liars_matched_denials",
        "family_pair_sensitivity",
    ):
        write_csv(args.out / f"{name}.csv", out[name])
    LOG.info("wrote %s", sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
