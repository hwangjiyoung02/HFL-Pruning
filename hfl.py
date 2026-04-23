"""
HFL training loop — Algorithm 1.

Hierarchy:  cloud → edge servers → devices.
Per global round:
  1. Cloud broadcasts w_G to all K edge servers.
  2. For E edge rounds:
       For each edge server k:
         - broadcast edge model to N_k devices
         - each device: importance calc → prune → T local SGD steps
         - edge aggregation (eq 12): avg only over devices that have each weight
  3. Cloud aggregation (eq 13): avg over K edge models.
"""
import numpy as np
from models import HFLCNN, copy_model
from pruning import compute_importance, create_pruning_mask, apply_mask
from wireless import (FAST_PARAMS, gen_channel_gains, gen_cpu_freqs,
                      uplink_rate, total_latency, snr_log2)
from optimization import make_dev_info, equal_bw_pruning, full_optimal


# ------------------------------------------------------------------ eval
def evaluate(model, X, y, bs=256):
    n = len(X)
    correct = 0
    loss_sum = 0.0
    nb = 0
    for i in range(0, n, bs):
        xb = X[i:i + bs]
        yb = y[i:i + bs]
        l, logits = model.compute_loss(xb, yb)
        correct += (logits.argmax(1) == yb).sum()
        loss_sum += l
        nb += 1
    return loss_sum / nb, correct / n * 100


# ------------------------------------------------------------------ aggregation
def edge_aggregate(edge_model, dev_models, dev_masks):
    """
    Eq (12): parameter-wise avg.
    Conv layers: plain average (all devices contribute).
    FC layers:   average only over devices whose mask = 1 for that weight.
    """
    state = edge_model.get_state()
    N = len(dev_models)

    # conv layers (trainable idx 0, 1)
    for key in state:
        li = int(key.split('_')[1])
        if li < 2:
            acc = np.zeros_like(state[key])
            for dm in dev_models:
                acc += dm.get_state()[key]
            state[key] = acc / N

    # FC layers (trainable idx 2, 3 → fc_idx 0, 1)
    for fc_i, ti in enumerate([2, 3]):
        wk = f'layer_{ti}_W'
        bk = f'layer_{ti}_b'
        ws = np.zeros_like(state[wk])
        wc = np.zeros_like(state[wk])
        bs = np.zeros_like(state[bk])
        bc = np.zeros_like(state[bk])
        for di, dm in enumerate(dev_models):
            ds = dm.get_state()
            if dev_masks[di] is not None and fc_i in dev_masks[di]:
                mw = dev_masks[di][fc_i]['W']
                mb = dev_masks[di][fc_i]['b']
            else:
                mw = np.ones_like(state[wk])
                mb = np.ones_like(state[bk])
            ws += ds[wk] * mw
            wc += mw
            bs += ds[bk] * mb
            bc += mb
        state[wk] = ws / np.maximum(wc, 1)
        state[bk] = bs / np.maximum(bc, 1)

    edge_model.set_state(state)
    return edge_model


def cloud_aggregate(global_model, edge_models):
    """Eq (13): simple average of edge models."""
    K = len(edge_models)
    state = global_model.get_state()
    avg = {k: np.zeros_like(v) for k, v in state.items()}
    for em in edge_models:
        es = em.get_state()
        for k in avg:
            avg[k] += es[k]
    for k in avg:
        avg[k] /= K
    global_model.set_state(avg)
    return global_model


# ------------------------------------------------------------------ main loop
def train_hfl(partitions, X_test, y_test, *,
              K=5, Nk=5, E=5, T=10, Q=10,
              lr=0.001, bs=128,
              scheme='none',        # 'none' | 'equal' | 'optimal' | 'fixed'
              fixed_rho=0.0,        # used when scheme='fixed'
              T_th=0.030,           # latency threshold (sec)
              wp=None,              # wireless params dict
              seed=42, verbose=True):
    """
    Args
        scheme: 'none'    — no pruning, equal bandwidth
                'equal'   — equal bandwidth, optimised pruning (Theorem 2)
                'optimal' — optimised bandwidth + pruning (Theorem 2+3)
                'fixed'   — fixed pruning ratio, equal bandwidth
    Returns
        dict of lists: global_round, test_loss, test_acc,
                       avg_rho, avg_bw, comm_cost, …
    """
    np.random.seed(seed)
    if wp is None:
        wp = FAST_PARAMS.copy()

    model = HFLCNN(seed=seed, fast_mode=True)
    Wc, Wf = model.W_conv, model.W_fully

    gains = gen_channel_gains(K, Nk, seed=seed + 100)
    freqs = gen_cpu_freqs(K, Nk, seed=seed + 200)

    log = dict(round=[], loss=[], acc=[], avg_rho=[], comm_cost=[])
    # accumulated comm cost per device over all Q*E rounds (for bar chart)
    dev_comm = np.zeros(K * Nk)

    for q in range(Q):
        edges = [copy_model(model) for _ in range(K)]
        round_rhos = []
        round_comm = 0

        for e in range(E):
            # per-edge-round fading (multiplicative Rayleigh around mean gain)
            rng_e = np.random.RandomState(seed + q * 1000 + e * 100)
            fade = {kn: float(np.abs(rng_e.randn() + 1j * rng_e.randn()) ** 2 / 2)
                    for kn in gains}

            for k in range(K):
                # build device info
                devs_info = []
                for n in range(Nk):
                    g = gains[(k, n)] * fade[(k, n)]
                    f = freqs[(k, n)]
                    devs_info.append(make_dev_info(
                        Wc, Wf, T, wp['C_n'], f, g,
                        wp['p_n'], wp['sigma2'], wp['q_hat'], wp['B']))

                # decide per-device pruning ratio & bandwidth
                if scheme == 'none':
                    rhos = np.zeros(Nk)
                    bws = np.full(Nk, 1.0 / Nk)
                elif scheme == 'fixed':
                    rhos = np.full(Nk, fixed_rho)
                    bws = np.full(Nk, 1.0 / Nk)
                elif scheme == 'equal':
                    rhos, bws = equal_bw_pruning(devs_info, T_th, wp['B'])
                elif scheme == 'optimal':
                    rhos, bws = full_optimal(devs_info, T_th, wp['B'])
                else:
                    raise ValueError(scheme)

                d_models = []
                d_masks = []
                for n in range(Nk):
                    did = k * Nk + n
                    Xd, yd = partitions[did]
                    dm = copy_model(edges[k])
                    rho = rhos[n]

                    if rho > 0:
                        # Alg 1 line 6: a few SGD steps then importance
                        wb = dm.get_fc_weights_flat()
                        idx = np.random.choice(len(Xd), min(bs, len(Xd)), replace=False)
                        dm.train_step(Xd[idx], yd[idx], lr=lr)
                        wa = dm.get_fc_weights_flat()
                        imp = compute_importance(wb, wa)
                        masks = create_pruning_mask(imp, rho, dm.get_fc_mask_shapes())
                        dm.set_fc_weights_flat(wb)   # reset
                        apply_mask(dm, masks)         # eq (5)
                    else:
                        masks = None

                    # Alg 1 lines 8-10: T local iterations
                    for _ in range(T):
                        idx = np.random.choice(len(Xd), min(bs, len(Xd)), replace=False)
                        dm.train_step(Xd[idx], yd[idx], lr=lr, masks=masks)

                    comm_n = Wc + (1 - rho) * Wf
                    d_models.append(dm)
                    d_masks.append(masks)
                    round_comm += comm_n
                    dev_comm[did] += comm_n
                    round_rhos.append(rho)

                edges[k] = edge_aggregate(edges[k], d_models, d_masks)

        model = cloud_aggregate(model, edges)
        loss, acc = evaluate(model, X_test, y_test)
        avg_rho = float(np.mean(round_rhos))

        log['round'].append(q + 1)
        log['loss'].append(float(loss))
        log['acc'].append(float(acc))
        log['avg_rho'].append(avg_rho)
        log['comm_cost'].append(float(round_comm))

        if verbose:
            print(f"[{scheme:>8}] q={q + 1:2d}  loss={loss:.4f}  "
                  f"acc={acc:5.1f}%  rho={avg_rho:.3f}  comm={round_comm:.0f}")

    log['dev_comm'] = dev_comm.tolist()
    return log


# ------------------------------------------------------------------ non-hierarchy
def train_non_hierarchy(partitions, X_test, y_test, *,
                        N=25, T=10, Q=10,
                        lr=0.001, bs=128, rho=0.3,
                        seed=42, verbose=True):
    """
    Non-hierarchy FL baseline (ref [10]):
    All devices communicate directly with cloud (no edge servers).
    Pruning applied to ENTIRE model (conv + FC) as in [10].
    """
    np.random.seed(seed)
    model = HFLCNN(seed=seed, fast_mode=True)
    Wc, Wf = model.W_conv, model.W_fully

    log = dict(round=[], loss=[], acc=[], comm_cost=[])

    for q in range(Q):
        d_models = []
        d_masks = []
        comm = 0

        for n in range(N):
            Xd, yd = partitions[n]
            dm = copy_model(model)

            if rho > 0:
                wb = dm.get_fc_weights_flat()
                idx = np.random.choice(len(Xd), min(bs, len(Xd)), replace=False)
                dm.train_step(Xd[idx], yd[idx], lr=lr)
                wa = dm.get_fc_weights_flat()
                imp = compute_importance(wb, wa)
                masks = create_pruning_mask(imp, rho, dm.get_fc_mask_shapes())
                dm.set_fc_weights_flat(wb)
                apply_mask(dm, masks)
            else:
                masks = None

            for _ in range(T):
                idx = np.random.choice(len(Xd), min(bs, len(Xd)), replace=False)
                dm.train_step(Xd[idx], yd[idx], lr=lr, masks=masks)

            d_models.append(dm)
            d_masks.append(masks)
            comm += Wc + (1 - rho) * Wf

        model = edge_aggregate(model, d_models, d_masks)

        loss, acc = evaluate(model, X_test, y_test)
        log['round'].append(q + 1)
        log['loss'].append(float(loss))
        log['acc'].append(float(acc))
        log['comm_cost'].append(float(comm))
        if verbose:
            print(f"[  nonHFL] q={q + 1:2d}  loss={loss:.4f}  acc={acc:5.1f}%")
    return log
