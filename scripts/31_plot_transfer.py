#!/usr/bin/env python
"""Plot fixed benchmark summaries and calibration; no fitting or score changes."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser(description=__doc__)
for name in ('stage1', 'liars', 'calibration', 'out'):
    ap.add_argument('--' + name, type=Path, required=True)
args = ap.parse_args()
a = json.loads(args.stage1.read_text())['metrics']['seeds']['42']['auc_intervals']
b = json.loads(args.liars.read_text())['primary']
c = json.loads(args.calibration.read_text())
names = ['probe', 'probe_plus_topology', 'track_a', 'controls_only', 'probe_plus_controls']
labels = ['Probe', 'Probe + topology', 'Topology alone', 'Simple controls', 'Probe + controls']
plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
fig, axes = plt.subplots(1, 2, figsize=(12, 5.1), gridspec_kw={'width_ratios':[1.4, 1]})
for i, name in enumerate(names):
    v = b['monitors'][name]
    axes[0].plot([a[name]['auc'], v['stage2_auc']], [i - .12, i + .12], color='#bbbbbb', linewidth=1)
    for point, lo, hi, y, color, label in [
        (a[name]['auc'], a[name]['lo'], a[name]['hi'], i - .12, '#246b8e', 'Apollo held-out'),
        (v['stage2_auc'], *v['stage2_interval'], i + .12, '#b15b35', 'Liars transfer')]:
        axes[0].errorbar(point, y, xerr=[[point - lo], [hi - point]], fmt='o',
                         capsize=3, color=color, label=label if i == 0 else None)
    v = c[name]
    lo, hi = v['credible_interval']
    axes[1].errorbar(v['recall'], i, xerr=[[v['recall']-lo],[hi-v['recall']]],
                     fmt='o', capsize=4, color='#517847')
axes[0].axvline(.5, color='#666666', linestyle='--', linewidth=1)
axes[0].set(xlim=(0,1), xlabel='AUROC · frozen score direction', title='Performance falls sharply under distribution shift')
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc='lower left', bbox_to_anchor=(.12,.065), ncol=2, fontsize=9)
axes[1].set(xlim=(-.01,.35), xlabel='Recall at Alpaca-derived 99th-percentile threshold',
            title='Primary Stage 1 calibrated recall')
for ax in axes:
    ax.set(yticks=np.arange(5), yticklabels=labels, ylim=(4.7,-.7))
    ax.grid(axis='x', alpha=.2)
fig.suptitle('Frozen primary seed 42 · distribution shift and operating point', fontsize=14)
fig.text(.5,.025,'Bars: 95% grouped Bayesian intervals, conditional on fitted monitors. Liars is teacher-forced replay of labeled responses from another model.',ha='center',fontsize=8.5)
fig.tight_layout(rect=(0,.14,1,.94))
args.out.mkdir(parents=True,exist_ok=True)
for extension in ('png','svg'):
    fig.savefig(args.out / f'transfer-calibration.{extension}',dpi=180)
