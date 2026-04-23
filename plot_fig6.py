#!/usr/bin/env python3
"""
Fig 6: Relationship among pruning ratio, bandwidth allocation,
       and computation capability in the optimal pruning scheme.

This is purely analytical — no training needed.  Uses Theorems 2+3.

Paper observation (Remark 2):
  - Higher compute freq → more bandwidth allocated, smaller pruning ratio.
  - Better channel → less bandwidth needed.

Usage:
  python scripts/plot_fig6.py --outdir figures/
"""
import argparse
import json
import os
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# import project modules
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import HFLCNN
from wireless import FAST_PARAMS, snr_log2
from optimization import make_dev_info, full_optimal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default='figures')
    ap.add_argument('--T_th', type=float, default=0.030)
    ap.add_argument('--save_json', default='results/fig6_analytical.json')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.dirname(args.save_json), exist_ok=True)

    wp = FAST_PARAMS.copy()
    model = HFLCNN(seed=42, fast_mode=True)
    Wc, Wf = model.W_conv, model.W_fully
    T = 10  # local iterations (paper Table II)

    g_fixed = 1e-7   # same channel gain for all devices
    freq_ghz = [3.0, 5.0, 7.0]   # paper Fig 6 x-axis

    results = {'freq_ghz': [], 'bw': [], 'rho': []}

    for fg in freq_ghz:
        f_target = fg * 1e9
        # 5 devices: device 0 has variable freq, others at 3 GHz
        devs = []
        for n in range(5):
            fn = f_target if n == 0 else 3e9
            devs.append(make_dev_info(
                Wc, Wf, T, wp['C_n'], fn, g_fixed,
                wp['p_n'], wp['sigma2'], wp['q_hat'], wp['B']))

        rhos, bws = full_optimal(devs, args.T_th, wp['B'])
        results['freq_ghz'].append(fg)
        results['bw'].append(float(bws[0]))
        results['rho'].append(float(rhos[0]))

    # save
    with open(args.save_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Saved analytical data → {args.save_json}')

    # ---- plot ----
    plt.rcParams.update({'font.size': 12, 'lines.linewidth': 2})
    fig, ax = plt.subplots(figsize=(7, 5))

    x = np.arange(len(freq_ghz))
    w = 0.32
    bars1 = ax.bar(x - w / 2, results['bw'], w,
                   label='Bandwidth Fraction', color='#1f77b4', alpha=0.85)
    bars2 = ax.bar(x + w / 2, results['rho'], w,
                   label='Pruning Ratio', color='#ff7f0e', alpha=0.85)

    for b in bars1:
        h = b.get_height()
        if h > 0.005:
            ax.text(b.get_x() + b.get_width() / 2, h + 0.01,
                    f'{h:.2f}', ha='center', va='bottom', fontsize=9)
    for b in bars2:
        h = b.get_height()
        if h > 0.005:
            ax.text(b.get_x() + b.get_width() / 2, h + 0.01,
                    f'{h:.2f}', ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Computation Frequency (GHz)')
    ax.set_ylabel('Bandwidth and Pruning Ratio Allocation')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{v}' for v in freq_ghz])
    ax.set_ylim(0, 1.0)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    out = os.path.join(args.outdir, 'fig6_pruning_bw_compute.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
