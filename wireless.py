"""
Wireless model.  Equations (9)-(16), parameters from Table II.

Table II values:
  Tx power    = 28 dBm
  CPU freq    = 3 GHz
  Noise       = -110 dBm
  Quant bit   = 64
  Bandwidth   = 20 MHz
  K=5, N_k=5, E=5, T=10, Q=10, lr=0.001, batch=128

For the fast-mode CNN (W_total ~ 10K instead of paper's 77K),
we scale C_n so that total latency lands in the same 25-50 ms regime.
"""
import numpy as np

# ---- paper values ----
PAPER_PARAMS = dict(
    p_n=10 ** (28 / 10) * 1e-3,   # 28 dBm  -> 0.631 W
    sigma2=10 ** (-110 / 10) * 1e-3,  # -110 dBm -> 1e-14 W
    q_hat=64,
    B=20e6,                        # 20 MHz
    C_n=20,                        # CPU cycles / weight (assumed; not in Table II)
)

# ---- calibrated for fast-mode CNN ----
FAST_PARAMS = dict(
    p_n=10 ** (28 / 10) * 1e-3,
    sigma2=10 ** (-110 / 10) * 1e-3,
    q_hat=64,
    B=5e6,                         # scaled down so comm latency is meaningful
    C_n=500,                       # scaled up to compensate for fewer weights
)


def snr_log2(g, p, s2):
    """log2(1 + g*p/sigma2)"""
    return np.log2(1 + g * p / s2)


def uplink_rate(b, B, g, p, s2):
    """Eq (10): R = b * B * log2(1 + g*p/sigma2)"""
    return b * B * snr_log2(g, p, s2)


def latency_components(W_conv, W_fully, T, C_n, f_n, q_hat, R_up):
    """
    Returns T_cmp_conv, T_com_conv, T_cmp_fully, T_com_fully.
    Eq (9): T_cmp = T*C_n*W / f_n
    Eq (11): T_up = q*W / R_up
    """
    T_cmp_conv = W_conv * T * C_n / f_n
    T_com_conv = W_conv * q_hat / R_up
    T_cmp_fully = W_fully * T * C_n / f_n
    T_com_fully = W_fully * q_hat / R_up
    return T_cmp_conv, T_com_conv, T_cmp_fully, T_com_fully


def total_latency(W_conv, W_fully, rho, T, C_n, f_n, q_hat, R_up):
    """Eq (14)-(15)."""
    W_rho = W_conv + (1 - rho) * W_fully
    return T * C_n * W_rho / f_n + q_hat * W_rho / R_up


def gen_channel_gains(K, N, seed=42):
    """Rayleigh fading + path-loss.  Returns dict (k,n) -> gain."""
    rng = np.random.RandomState(seed)
    g = {}
    for k in range(K):
        for n in range(N):
            d = rng.uniform(50, 200)
            h = (rng.randn() + 1j * rng.randn()) / np.sqrt(2)
            g[(k, n)] = float(np.abs(h) ** 2 * d ** (-3.0))
    return g


def gen_cpu_freqs(K, N, f_min=3e9, f_max=3e9, seed=42):
    """Fixed at 3 GHz by default (Table II). Set f_min != f_max for random."""
    if f_min == f_max:
        return {(k, n): f_min for k in range(K) for n in range(N)}
    rng = np.random.RandomState(seed)
    return {(k, n): rng.uniform(f_min, f_max) for k in range(K) for n in range(N)}
