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
        results['bw'].append([float(v) for v in bws])
        results['rho'].append([float(v) for v in rhos])

    # save
    with open(args.save_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Saved analytical data → {args.save_json}')

    # ---- plot ----
    plt.rcParams.update({'font.size': 12, 'lines.linewidth': 2})
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    x = np.arange(len(freq_ghz))
    width = 0.14
    offsets = (np.arange(5) - 2) * width
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    bw_values = np.array(results['bw'])
    rho_values = np.array(results['rho'])

    for dev in range(5):
        axes[0].bar(x + offsets[dev], bw_values[:, dev], width,
                    label=f'Device {dev}', color=colors[dev], alpha=0.85)
        axes[1].bar(x + offsets[dev], rho_values[:, dev], width,
                    label=f'Device {dev}', color=colors[dev], alpha=0.85)

    axes[0].set_ylabel('Bandwidth Fraction')
    axes[1].set_ylabel('Pruning Ratio')
    axes[1].set_xlabel('Device 0 Computation Frequency (GHz)')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f'{v}' for v in freq_ghz])

    for ax in axes:
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(ncol=5, fontsize=9, loc='upper center')

    plt.tight_layout()

    out = os.path.join(args.outdir, 'fig6_pruning_bw_compute.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
