#!/usr/bin/env python3
"""
Run the paper-style experiments without overwriting previous outputs.

Each invocation creates:
  results/<run_id>/
  figures/<run_id>/

Example:
  python3 run_experiments.py
  python3 run_experiments.py --run-name eq34_fix --Q 3 --n-train 2000 --n-test 500
"""
import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


SCHEMES = [
    ("optimal", "fig4_optimal", []),
    ("equal", "fig4_equal", []),
    ("none", "fig4_nopruning", []),
    ("nonhfl", "fig4_nonhfl", ["--rho", "0.3"]),
]


def unique_run_paths(results_root, figures_root, run_id):
    suffix = 1
    candidate = run_id
    while (results_root / candidate).exists() or (figures_root / candidate).exists():
        candidate = f"{run_id}_{suffix:02d}"
        suffix += 1
    results_dir = results_root / candidate
    figures_dir = figures_root / candidate
    results_dir.mkdir(parents=True)
    figures_dir.mkdir(parents=True)
    return results_dir, figures_dir


def run(cmd, env=None):
    print("\n$ " + " ".join(str(part) for part in cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def parse_args():
    p = argparse.ArgumentParser(description="Run HFL pruning experiments into fresh output folders.")
    p.add_argument("--run-name", default=None, help="Optional suffix for the timestamped run folder.")
    p.add_argument("--results-root", default="results", help="Root folder for JSON results.")
    p.add_argument("--figures-root", default="figures", help="Root folder for generated figures.")

    p.add_argument("--dataset", default="fmnist", choices=["mnist", "fmnist", "cifar10"])
    p.add_argument("--n-train", type=int, default=50000)
    p.add_argument("--n-test", type=int, default=10000)
    p.add_argument("--iid", type=int, default=1, help="1=IID, 0=non-IID")

    p.add_argument("--K", type=int, default=5)
    p.add_argument("--Nk", type=int, default=5)
    p.add_argument("--E", type=int, default=5)
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--Q", type=int, default=10)

    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--T-th", type=float, default=0.030)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--skip-fig6", action="store_true", help="Skip analytical Fig. 6 generation.")
    return p.parse_args()


def main():
    args = parse_args()
    repo = Path(__file__).resolve().parent

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = timestamp if args.run_name is None else f"{timestamp}_{args.run_name}"

    results_dir, figures_dir = unique_run_paths(
        repo / args.results_root,
        repo / args.figures_root,
        run_id,
    )
    mpl_config_dir = results_dir / "_matplotlib"
    mpl_config_dir.mkdir()
    env = os.environ.copy()
    env["MPLCONFIGDIR"] = str(mpl_config_dir)

    common = [
        "--dataset", args.dataset,
        "--n_train", str(args.n_train),
        "--n_test", str(args.n_test),
        "--iid", str(args.iid),
        "--K", str(args.K),
        "--Nk", str(args.Nk),
        "--E", str(args.E),
        "--T", str(args.T),
        "--Q", str(args.Q),
        "--lr", str(args.lr),
        "--bs", str(args.bs),
        "--T_th", str(args.T_th),
        "--seed", str(args.seed),
        "--outdir", str(results_dir),
    ]
    if args.quiet:
        common.append("--quiet")

    for scheme, tag, extra in SCHEMES:
        run([
            sys.executable, str(repo / "main.py"),
            "--scheme", scheme,
            "--tag", tag,
            *common,
            *extra,
        ], env=env)

    run([
        sys.executable, str(repo / "plot_fig4.py"),
        "--results", str(results_dir),
        "--outdir", str(figures_dir),
    ], env=env)

    if not args.skip_fig6:
        run([
            sys.executable, str(repo / "plot_fig6.py"),
            "--outdir", str(figures_dir),
            "--save_json", str(results_dir / "fig6_analytical.json"),
            "--T_th", str(args.T_th),
        ], env=env)

    print("\nDone.")
    print(f"Results: {results_dir}")
    print(f"Figures: {figures_dir}")


if __name__ == "__main__":
    main()
