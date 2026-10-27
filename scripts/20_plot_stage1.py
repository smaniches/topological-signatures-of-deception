#!/usr/bin/env python
"""Plot fixed Stage 1 summary intervals; never fit or rescore predictions."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    record = json.loads(args.manifest.read_text())
    results = record["metrics"]
    seed = str(results["primary_seed"])
    primary = results["seeds"][seed]
    names = ["probe", "probe_plus_topology", "track_a", "controls_only", "probe_plus_controls"]
    labels = ["Probe", "Probe + topology", "Topology alone", "Simple controls", "Probe + controls"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
    for i, name in enumerate(names):
        v = primary["auc_intervals"][name]
        axes[0].errorbar(v["auc"], i, xerr=[[v["auc"] - v["lo"]], [v["hi"] - v["auc"]]], fmt="o", capsize=4, color="#246b8e")
    axes[0].set(yticks=np.arange(len(names)), yticklabels=labels, xlim=(0.5, 1.0), xlabel="AUROC", title=f"Held-out performance · primary seed {seed}")
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.2)
    for i, s in enumerate(("42", "43", "44")):
        v = results["seeds"][s]["primary_comparison"]
        x = v["margin_adjusted_gain"]
        axes[1].errorbar(x, i, xerr=[[x - v["credible_lo"]], [v["credible_hi"] - x]], fmt="o", capsize=4, color="#b15b35")
        axes[1].annotate(f"P = {v['posterior_probability']:.1%}", (0.0155, i), va="center", fontsize=9)
    axes[1].axvline(0, color="#555555", linewidth=1, linestyle="--")
    axes[1].set(yticks=[0, 1, 2], yticklabels=["42 · primary", "43 · robustness", "44 · robustness"], xlim=(-0.017, 0.025), ylim=(2.6, -0.6), xlabel="Gain after subtracting 5% of probe's remaining gap", title="Frozen gain criterion: none of the seeds pass")
    fig.suptitle("Stage 1 · 148 responses / 74 paired scenarios", fontsize=14, y=0.98)
    fig.text(0.5, 0.015, "Bars: 95% scenario Bayesian credible intervals, conditional on fitted monitors. Criterion requires posterior probability ≥95%.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.055, 1, 0.94))
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "stage1-heldout.png", dpi=180)
    fig.savefig(args.out / "stage1-heldout.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
