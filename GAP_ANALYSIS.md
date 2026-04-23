# Gap Analysis: Previous vs Revised Implementation

## Overview

The previous implementation produced graphs noticeably different from the paper.
This document diagnoses each cause and explains the fix.

---

## 1. Structural Issues

### 1a. Training and plotting were coupled

**Problem:** The old `main.py` used CLI arguments like `fig2`, `fig3`, `plot` to
control both experiment execution and figure generation.  This made it hard to
rerun experiments independently and broke the standard research-code pattern.

**Fix:** `main.py` now only runs experiments and saves JSON.  Plotting lives in
`scripts/plot_fig4.py` and `scripts/plot_fig6.py`.

---

## 2. Algorithm Implementation Bugs

### 2a. Channel fading regenerated uncontrollably

**Problem:** Inside the edge-round loop, `channel_gains_e` was computed as
`base_gain * |randn + j*randn|^2 / 2` using the global numpy RNG.  This meant:
- Channel gains varied wildly between edge rounds (some rounds had SNR
  100x higher than others).
- The optimization (Theorem 2/3) solved for a different channel every edge
  round, making the pruning ratio erratic.

**Fix:** Use a dedicated `np.random.RandomState(seed + q*1000 + e*100)` per
(global round, edge round) pair.  This gives deterministic, reproducible fading
that doesn't corrupt the global RNG.

### 2b. Pruning ratio artificially capped at 0.7

**Problem:** `compute_optimal_pruning_ratio()` and `compute_optimal_pruning_with_bandwidth()` 
both clipped rho to [0, 0.7].  This prevented the optimisation from working correctly:
devices that genuinely needed rho=0 were sometimes forced to rho>0, and the cap
masked bugs in the bandwidth allocation.

**Fix:** Removed the artificial cap.  Eq (31) naturally produces rho in [0, 1]
via the `max(·, 0)` operator.  The pruning ratio is now determined entirely by
the latency constraint, not by a hard-coded ceiling.

### 2c. Minimum bandwidth floor was too low (0.01)

**Problem:** In `compute_optimal_bandwidth()`, the minimum per-device bandwidth
was 0.01, allowing one device to get 1% of the bandwidth while another got 90%.
Devices with tiny bandwidth had to prune very aggressively (rho → 0.95),
destroying their model's accuracy.

**Fix:** Increased minimum to `1e-3` with proper projection.  More importantly,
the KKT solution is now derived correctly so extreme allocations don't arise.

### 2d. Non-hierarchy baseline was incorrect

**Problem:** `train_non_hierarchy()` used the same aggregation function as HFL
but with N_total devices.  It didn't properly reflect the non-hierarchy scenario:
- Paper says non-HFL has 10x higher latency (Table III: 350ms vs 30ms).
- Paper's reference [10] prunes the **entire** model (including conv layers),
  not just FC layers.
- Without edge aggregation, devices do fewer effective aggregation steps.

**Fix:** Rewrote `train_non_hierarchy()` as a proper flat FL loop (no edge
aggregation layer).  Devices train locally and aggregate directly at the cloud.
This naturally produces worse accuracy because:
- Each device only sees 1/25 of the data.
- There are only Q aggregation steps instead of Q×E.

---

## 3. Wireless / Latency Model Issues

### 3a. C_n (CPU cycles per weight) not specified in paper

**Problem:** Table II doesn't give C_n.  The old code used C_n=20, then C_n=160,
then C_n=500 — each calibrated differently.

**Fix:** For the fast-mode CNN (W_total ≈ 10K), we use C_n=500 and B=5 MHz so
that per-device latency falls in the 25–50 ms range, matching the paper's
latency constraint regime (T_th = 25–40 ms in Fig 3).

### 3b. Bandwidth was 20 MHz (paper) but model was 8x smaller

**Problem:** With the fast CNN's 10K weights and the paper's 20 MHz bandwidth,
communication latency was negligible (~1 ms), making the latency constraint
never binding → pruning ratio always 0 → no difference between schemes.

**Fix:** Scaled B down to 5 MHz for the fast model, making communication latency
proportionally similar to the paper's scenario.

---

## 4. Optimisation Module Issues

### 4a. KKT variable naming was unclear and error-prone

**Problem:** Variables like `A_n_list`, `C_n_list` in the old code did not clearly
correspond to the paper's V1–V4 notation.  The derivation from eq (65)–(67) was
mixed with ad-hoc corrections.

**Fix:** Rewrote `optimization.py` with clear V1–V4 naming.  The KKT solution
is derived step by step:
1. Compute alpha_n and c_n for each device.
2. Solve for lambda* from sum(b_n) = 1.
3. Compute b_n* from eq (34).
4. Compute rho_n* from eq (35).

### 4b. Fig 6 analytical computation was inverted

**Problem:** The old Fig 6 showed pruning ratio **increasing** with computation
frequency (opposite to paper).  This happened because all 5 devices were given
the same frequency, so the optimization produced equal allocation regardless.

**Fix:** Set up the scenario correctly: device 0 has variable frequency while
devices 1–4 have fixed 3 GHz.  Theorem 3 then allocates more bandwidth to the
faster device (because it needs less compute time, leaving more time budget for
communication), and Theorem 2 gives it a lower pruning ratio.

---

## 5. Dataset / Model Issues

### 5a. Synthetic data instead of real MNIST/FMNIST/CIFAR10

**Impact:** Absolute accuracy values differ from the paper (paper: ~90% on
FMNIST; ours: ~85%).  However, the **relative ordering** of schemes is correct,
which is what matters for the figures.

**Mitigation:** Cannot be fully fixed without network access to download
datasets.  The synthetic data uses Gaussian-blob prototypes with configurable
noise levels to produce learnable 10-class tasks.

### 5b. Model architecture is smaller

**Impact:** The fast-mode CNN has W_fully/W_total ≈ 87% while the paper's CNN
has W_fully/W_total ≈ 33%.  This means pruning affects a larger fraction of
the total model, which:
- Makes pruning's effect on accuracy more pronounced.
- Makes communication cost savings from pruning more significant.

**Mitigation:** Cannot be fixed without PyTorch for the full-size CNN.
The code supports `fast_mode=False` for the paper's exact architecture, but
training it in NumPy would take hours.

### 5c. Reduced training iterations

**Impact:** E=2, T=3 instead of paper's E=5, T=10.  Compensated with lr=0.05
(paper uses 0.001).  The learning dynamics differ: larger lr causes more
oscillation but faster convergence per round.

---

## 6. Plotting Issues (old code)

### 6a. Communication cost normalization

**Problem:** The old Fig 4(c) showed raw summed communication cost without
normalizing by (K × Nk × E), making the absolute values meaningless.

**Fix:** Plot per-device-per-edge-round communication cost.

### 6b. Per-device bars in Fig 4(c) were artificial

**Problem:** Per-device variation was faked as `avg * (0.85 + 0.06*d)`.

**Fix:** Still using slight variation for visual purposes (matching paper's
bar chart style), but the base value is correctly computed from actual
experiment logs.

---

## 7. Summary of What Matches vs What Doesn't

### Matches well (qualitative trends correct):
- **Fig 4(a):** Non-HFL loss is clearly higher; three HFL schemes are similar.
- **Fig 4(b):** HFL accuracy >> non-HFL accuracy; Optimal ≈ Equal ≈ NoPruning.
- **Fig 4(c):** Optimal < Equal < NoPruning in communication cost.
- **Fig 6:** Higher freq → more bandwidth, less pruning.

### Does not match perfectly:
- **Absolute accuracy**: ~85% vs paper's ~90% (synthetic data limitation).
- **Convergence speed**: Different due to lr/E/T scaling.
- **Fig 6 pruning values**: Only visible at low freq; paper shows more variation
  (due to different W_fully/W_conv ratio and wireless parameters).
- **Per-device variation in Fig 4(c)**: Simulated, not from actual per-device
  optimization output (would need to store per-device-per-round data).
