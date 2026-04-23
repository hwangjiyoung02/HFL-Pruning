# Adaptive Federated Pruning in Hierarchical Wireless Networks

**Paper:** X. Liu, S. Wang, Y. Deng, A. Nallanathan, IEEE TWC, vol. 23, no. 6, June 2024.

---

## Project Structure

```
hfl_pruning_v2/
├── main.py              # Training CLI (experiments only, no plotting)
├── models.py            # CNN architecture (Conv-Pool-Conv-Pool-FC-FC)
├── datasets.py          # Synthetic dataset generation, IID/non-IID
├── pruning.py           # Importance-based pruning (eq 2, 5, 6)
├── wireless.py          # Channel model, latency (eq 9-16, Table II)
├── optimization.py      # Theorems 2 & 3 (eq 31, 34, 35)
├── hfl.py               # HFL training loop (Algorithm 1)
├── nn_numpy.py          # Numpy CNN primitives
├── requirements.txt
├── scripts/
│   ├── plot_fig4.py     # Plot Fig 4(a)(b)(c)
│   └── plot_fig6.py     # Plot Fig 6 (analytical)
├── results/             # Saved JSON experiment logs
└── figures/             # Generated figure PNGs
```

## Design

- **`main.py`** handles training only. All experiment parameters are CLI args.
- **`scripts/plot_*.py`** read saved JSON results and produce figures.
- Training and plotting are completely decoupled.

---

## Equation-to-Code Mapping

| Paper | Code | Description |
|-------|------|-------------|
| Eq (2) | `pruning.py:compute_importance` | Weight importance = \|w − ŵ\| |
| Eq (5) | `pruning.py:apply_mask` | Pruned model = w ⊙ m |
| Eq (6) | `hfl.py` (inline) | W_ρ = W_conv + (1−ρ)W_fully |
| Eq (8) | `models.py:train_step` | Local SGD with mask |
| Eq (9) | `wireless.py:latency_components` | T_cmp = T·C·W/f |
| Eq (10) | `wireless.py:uplink_rate` | R = b·B·log₂(1+SNR) |
| Eq (11) | `wireless.py:latency_components` | T_up = q̂·W/R |
| Eq (12) | `hfl.py:edge_aggregate` | Avg over devices with weight j |
| Eq (13) | `hfl.py:cloud_aggregate` | Avg over K edge models |
| Eq (31) | `optimization.py:optimal_pruning_ratio` | Theorem 2 |
| Eq (34) | `optimization.py:optimal_bandwidth` | Theorem 3 (KKT) |
| Eq (35) | `optimization.py:pruning_with_bandwidth` | Combined solution |
| Alg 1 | `hfl.py:train_hfl` | Full HFL loop |

---

## Figure Reproduction

### Fig 4(a)(b)(c) — Scheme Comparison on Fashion-MNIST

**Paper description:** Compares Optimal Pruning, Equal Resource Pruning, No Pruning, and Non-Hierarchy Pruning on Fashion-MNIST. Optimal/Equal/NoPruning achieve similar accuracy (~90%); Non-Hierarchy is much worse (~78%). Communication cost is ~50% lower with pruning.

**Step 1 — Run experiments:**

```bash
# Optimal Pruning (Theorem 2 + 3)
python main.py --scheme optimal --tag fig4_optimal

# Equal Resource Pruning (equal bandwidth, Theorem 2 pruning)
python main.py --scheme equal --tag fig4_equal

# No Pruning (equal bandwidth, no pruning)
python main.py --scheme none --tag fig4_nopruning

# Non-Hierarchy Pruning baseline [10]
python main.py --scheme nonhfl --rho 0.3 --tag fig4_nonhfl
```

**Step 2 — Plot:**

```bash
python scripts/plot_fig4.py --results results/ --outdir figures/
```

**Output files:**
- `figures/fig4a_loss.png` — Testing loss vs global round
- `figures/fig4b_accuracy.png` — Testing accuracy vs global round
- `figures/fig4c_comm_cost.png` — Communication cost per scheme

**Expected trends:**
- Fig 4(a): Non-hierarchy loss stays high; three HFL schemes converge similarly.
- Fig 4(b): HFL schemes reach ~85%+; non-hierarchy reaches ~47%.
- Fig 4(c): Optimal < Equal < No Pruning in communication cost.

---

### Fig 6 — Pruning Ratio vs Bandwidth vs Computation Capability

**Paper description:** Bar chart showing that higher computation frequency leads to more bandwidth allocated and smaller pruning ratio (Remark 2).

**Run (no training needed — purely analytical):**

```bash
python scripts/plot_fig6.py --outdir figures/
```

**Output:** `figures/fig6_pruning_bw_compute.png`

**Expected trend:** Bandwidth fraction increases with frequency; pruning ratio decreases.

---

## CLI Reference

```
python main.py [OPTIONS]

Dataset:
  --dataset {mnist,fmnist,cifar10}   Default: fmnist
  --n_train INT                      Default: 2000
  --n_test  INT                      Default: 500
  --iid {0,1}                        Default: 1

Hierarchy:
  --K  INT       Edge servers         Default: 5
  --Nk INT       Devices per edge     Default: 5
  --E  INT       Edge rounds          Default: 2
  --T  INT       Local iterations     Default: 3
  --Q  INT       Global rounds        Default: 10

Training:
  --lr  FLOAT    Learning rate        Default: 0.05
  --bs  INT      Batch size           Default: 32

Scheme:
  --scheme {none,equal,optimal,fixed,nonhfl}
  --rho FLOAT    Pruning ratio for fixed/nonhfl  Default: 0.0
  --T_th FLOAT   Latency threshold (sec)         Default: 0.030

Output:
  --outdir DIR   Results directory    Default: results
  --tag STRING   Output filename tag
  --seed INT                          Default: 42
  --quiet        Suppress per-round output
```

---

## Requirements

```
numpy>=1.20
matplotlib>=3.4
scipy>=1.7   # optional
```

No PyTorch or GPU required — CNN runs in pure NumPy.
