#!/usr/bin/env python3
"""
Training entry point.  Run experiments and save results to JSON.
Plotting is handled separately by scripts in scripts/.

Usage examples:
  python main.py --scheme optimal --T_th 0.030 --tag fig4_optimal
  python main.py --scheme none --tag fig4_nopruning
  python main.py --scheme nonhfl --rho 0.3 --tag fig4_nonhfl
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

from datasets import generate_dataset, partition_iid, partition_noniid
from hfl import train_hfl, train_non_hierarchy


def parse_args():
    p = argparse.ArgumentParser(description='HFL Pruning Experiments')

    # dataset
    p.add_argument('--dataset', default='fmnist',
                   choices=['mnist', 'fmnist', 'cifar10'])
    p.add_argument('--n_train', type=int, default=50000)
    p.add_argument('--n_test', type=int, default=10000)
    p.add_argument('--iid', type=int, default=1, help='1=IID, 0=non-IID')

    # hierarchy
    p.add_argument('--K', type=int, default=5, help='edge servers')
    p.add_argument('--Nk', type=int, default=5, help='devices per edge')
    p.add_argument('--E', type=int, default=5, help='edge rounds')
    p.add_argument('--T', type=int, default=10, help='local iterations')
    p.add_argument('--Q', type=int, default=10, help='global rounds')

    # optimiser
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--bs', type=int, default=128)

    # pruning / scheme
    p.add_argument('--scheme', default='none',
                   choices=['none', 'equal', 'optimal', 'fixed', 'nonhfl'])
    p.add_argument('--rho', type=float, default=0.0,
                   help='fixed pruning ratio (scheme=fixed or nonhfl)')
    p.add_argument('--T_th', type=float, default=0.030,
                   help='latency threshold in seconds')

    # misc
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--outdir', default='results')
    p.add_argument('--tag', default=None,
                   help='output filename tag (default: auto)')
    p.add_argument('--quiet', action='store_true')

    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # ---- tag for output file ----
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if args.tag is None:
        args.tag = f'{args.scheme}_{timestamp}'

    print(f'=== Experiment: {args.tag} ===')
    print(f'    scheme={args.scheme}  dataset={args.dataset}  '
          f'Q={args.Q} E={args.E} T={args.T}  lr={args.lr}  '
          f'rho={args.rho}  T_th={args.T_th*1000:.0f}ms  seed={args.seed}')

    # ---- data ----
    X_tr, y_tr, X_te, y_te = generate_dataset(
        args.dataset, args.n_train, args.n_test, args.seed, img_size=16)
    N_total = args.K * args.Nk
    if args.iid:
        parts = partition_iid(X_tr, y_tr, N_total, args.seed)
    else:
        parts = partition_noniid(X_tr, y_tr, N_total, seed=args.seed)

    # ---- train ----
    t0 = time.time()
    if args.scheme == 'nonhfl':
        log = train_non_hierarchy(
            parts, X_te, y_te,
            N=N_total, T=args.T, Q=args.Q,
            lr=args.lr, bs=args.bs, rho=args.rho,
            seed=args.seed, verbose=not args.quiet)
    else:
        log = train_hfl(
            parts, X_te, y_te,
            K=args.K, Nk=args.Nk, E=args.E, T=args.T, Q=args.Q,
            lr=args.lr, bs=args.bs,
            scheme=args.scheme, fixed_rho=args.rho, T_th=args.T_th,
            seed=args.seed, verbose=not args.quiet)
    elapsed = time.time() - t0
    print(f'    Done in {elapsed:.1f}s')

    # ---- save ----
    result = dict(
        args=vars(args),
        log=log,
        elapsed=elapsed,
    )
    outpath = os.path.join(args.outdir, f'{args.tag}.json')
    with open(outpath, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'    Saved → {outpath}')


if __name__ == '__main__':
    main()
