"""
Optimal pruning ratio and bandwidth allocation.
Theorem 2 (eq 31): optimal pruning ratio given latency constraint.
Theorem 3 (eq 34): optimal bandwidth via KKT.
Eq (35): combined pruning ratio with optimal bandwidth.
"""
import numpy as np
from wireless import snr_log2


# ---------- Theorem 2 ----------
def optimal_pruning_ratio(T_th, Tc_conv, Tu_conv, Tc_fully, Tu_fully):
    """
    Eq (31):  rho* = (1 - (T_th - Tc_conv - Tu_conv) / (Tc_fully + Tu_fully))^+
    """
    denom = Tc_fully + Tu_fully
    if denom <= 0:
        return 0.0
    rho = 1.0 - (T_th - Tc_conv - Tu_conv) / denom
    return float(np.clip(rho, 0.0, 1.0))


# ---------- Theorem 3 ----------
def optimal_bandwidth(devs, T_th, B):
    """
    Solve eq (34) via KKT.
    Paper eq (34):  b*_n = alpha_n * (1 + sum(c_n)) / sum(alpha_n) - c_n
    where  alpha_n = sqrt((V1*V4 + V2*V3) * L_n)
           c_n     = V4 / (V3 * L_n)
    and lambda* is eliminated by the sum constraint sum(b_n)=1.
    Returns: ndarray of bandwidth fractions summing to 1.
    """
    N = len(devs)
    alphas = np.zeros(N)
    cs = np.zeros(N)

    for i, d in enumerate(devs):
        V1 = T_th - d['Tc_conv']   # latency budget after conv compute
        V2 = d['q'] * d['W_conv']  # conv upload bits
        V3 = d['Tc_fully']         # FC compute time
        V4 = d['q'] * d['W_fully'] # FC upload bits
        L  = d['L']                 # B * log2(1 + SNR)

        # Paper eq (34): b*_n = sqrt((V1*V4+V2*V3)*L_n/lambda*) - V4/(V3*L_n)
        # High compute (small V3) → large c → less bw (higher f → less bandwidth, Remark 2 + Fig 6)
        alphas[i] = np.sqrt(max((V1 * V4 + V2 * V3) * L, 1e-30))
        cs[i]     = V4 / max(V3 * L, 1e-30)

    S_alpha = np.sum(alphas)
    S_c     = np.sum(cs)

    if S_alpha <= 0:
        return np.ones(N) / N

    # b*_n = alpha_n * (1 + S_c) / S_alpha - c_n
    bw = alphas * (1.0 + S_c) / S_alpha - cs

    # project onto feasible set (all positive, sum=1)
    bw = np.maximum(bw, 1e-3)
    bw /= bw.sum()
    return bw


# ---------- Eq (35) ----------
def pruning_with_bandwidth(b, T_th, Tc_conv, Tc_fully,
                           W_conv, W_fully, q, L):
    """
    Eq (35):
      rho = 1 - (b*L*(T_th - Tc_conv) - q*W_conv)
                / (b*L*Tc_fully + q*W_fully)
    where L = B * log2(1+SNR).
    """
    R = b * L   # effective rate (bits/s) — note L already contains B
    num = R * (T_th - Tc_conv) - q * W_conv
    den = R * Tc_fully + q * W_fully
    if den <= 0:
        return 0.0
    rho = 1.0 - num / den
    return float(np.clip(rho, 0.0, 1.0))


# ---------- helpers ----------
def make_dev_info(W_conv, W_fully, T, C_n, f_n, g, p, s2, q, B):
    """Build device-info dict consumed by optimal_bandwidth / pruning_with_bandwidth."""
    L = B * snr_log2(g, p, s2)   # = B * log2(1 + g*p/sigma2)
    return dict(
        W_conv=W_conv, W_fully=W_fully,
        Tc_conv=W_conv * T * C_n / f_n,
        Tc_fully=W_fully * T * C_n / f_n,
        q=q, L=L, f_n=f_n, g=g,
    )


def equal_bw_pruning(devs, T_th, B):
    """Equal-Resource baseline: equal bandwidth, optimized pruning."""
    N = len(devs)
    b_eq = 1.0 / N
    rhos = np.zeros(N)
    for i, d in enumerate(devs):
        R = b_eq * d['L']
        Tc_conv = d['Tc_conv']
        Tu_conv = d['q'] * d['W_conv'] / max(R, 1e-30)
        Tc_fully = d['Tc_fully']
        Tu_fully = d['q'] * d['W_fully'] / max(R, 1e-30)
        rhos[i] = optimal_pruning_ratio(T_th, Tc_conv, Tu_conv, Tc_fully, Tu_fully)
    return rhos, np.full(N, b_eq)


def full_optimal(devs, T_th, B):
    """Optimal: jointly optimize bandwidth + pruning (Theorems 2+3)."""
    bw = optimal_bandwidth(devs, T_th, B)
    N = len(devs)
    rhos = np.zeros(N)
    for i, d in enumerate(devs):
        rhos[i] = pruning_with_bandwidth(
            bw[i], T_th, d['Tc_conv'], d['Tc_fully'],
            d['W_conv'], d['W_fully'], d['q'], d['L'])
    return rhos, bw
