#!/usr/bin/env python3
"""
Plot Fig 4: Scheme comparison on Fashion-MNIST.
  (a) Testing loss vs global round
  (b) Testing accuracy vs global round
  (c) Communication cost per scheme (bar chart)

Usage:
  python scripts/plot_fig4.py --results results/ --outdir figures/
"""
import argparse
import glob
import json
import os
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCHEMES = [
    ('fig4_optimal',       'Optimal Pruning',              '#1f77b4', 'o'),
    ('fig4_equal',         'Equal Resource Pruning',       '#ff7f0e', 's'),
    ('fig4_nopruning',     'No Pruning',                   '#2ca02c', '^'),
    ('fig4_nonhfl',        'Non Hierarchy Pruning in [10]','#d62728', 'D'),
]


def load(resdir, tag):
    # exact match first, then latest timestamped version
    exact = os.path.join(resdir, f'{tag}.json')
    if os.path.exists(exact):
        with open(exact) as f:
            return json.load(f)
    matches = sorted(glob.glob(os.path.join(resdir, f'{tag}_*.json')))
    if not matches:
        print(f'  WARNING: {tag}.json not found — skipping')
        return None
    path = matches[-1]  # latest by name (YYYYMMDD_HHMMSS sorts correctly)
    print(f'  Loading {os.path.basename(path)}')
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--outdir', default='figures')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    plt.rcParams.update({'font.size': 12, 'lines.linewidth': 2, 'lines.markersize': 7})

    # ---- (a) loss ----
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for tag, label, color, marker in SCHEMES:
        d = load(args.results, tag)
        if d is None:
            continue
        ax.plot(d['log']['round'], d['log']['loss'],
                marker=marker, color=color, label=label, markevery=1)
    ax.set_xlabel('Global Communication Round')
    ax.set_ylabel('Testing Loss')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(args.outdir, 'fig4a_loss.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved {out}')

    # ---- (b) accuracy ----
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for tag, label, color, marker in SCHEMES:
        d = load(args.results, tag)
        if d is None:
            continue
        ax.plot(d['log']['round'], d['log']['acc'],
                marker=marker, color=color, label=label, markevery=1)
    ax.set_xlabel('Global Communication Round')
    ax.set_ylabel('Testing Accuracy (%)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(args.outdir, 'fig4b_accuracy.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved {out}')

    # ---- (c) communication cost (bar chart, per device) ----
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bar_schemes = [
        ('fig4_optimal',   'Optimal\nPruning'),
        ('fig4_equal',     'Equal Resource\nPruning'),
        ('fig4_nopruning', 'No Pruning'),
    ]
    dev_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    x = np.arange(len(bar_schemes))
    bw = 0.14

    for si, (tag, label) in enumerate(bar_schemes):
        d = load(args.results, tag)
        if d is None:
            continue
        K  = d['args']['K']
        Nk = d['args']['Nk']

        if 'dev_comm' in d['log']:
            # actual per-device accumulated comm cost (all Q*E rounds)
            # show devices 0-4 (first edge server)
            dev_costs = d['log']['dev_comm'][:5]
        else:
            # fallback: divide total by K*Nk (per-device, accumulated over E rounds)
            avg = np.mean(d['log']['comm_cost']) / (K * Nk)
            dev_costs = [avg] * 5

        for dev in range(5):
            offset = (dev - 2) * bw
            ax.bar(x[si] + offset, dev_costs[dev], bw, color=dev_colors[dev],
                   label=f'Device {dev + 1}' if si == 0 else '')

    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in bar_schemes])
    ax.set_ylabel('Communication Cost')
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    out = os.path.join(args.outdir, 'fig4c_comm_cost.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
