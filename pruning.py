"""
Importance-based pruning.  Paper equations (2), (5), (6).
Only FC layers are pruned; conv layers are never pruned (Sec III-A).
"""
import numpy as np


def compute_importance(w_before, w_after):
    """Eq (2): I_hat_{n,j} = |w_{n,j} - w_hat_{n,j}|"""
    return np.abs(w_before - w_after)


def create_pruning_mask(importance, rho, fc_shapes):
    """
    Given importance scores and pruning ratio rho, prune the bottom
    rho * W_fully weights by setting their mask to 0.
    Returns dict: fc_layer_idx -> {'W': mask_array, 'b': mask_array}
    """
    total = len(importance)
    n_prune = int(rho * total)
    n_prune = min(n_prune, total - 1)

    flat_mask = np.ones(total, dtype=np.float32)
    if n_prune > 0:
        flat_mask[np.argsort(importance)[:n_prune]] = 0.0

    masks = {}
    idx = 0
    layer_idx = 0
    i = 0
    while i < len(fc_shapes):
        _, w_shape = fc_shapes[i]
        _, b_shape = fc_shapes[i + 1]
        ws = int(np.prod(w_shape))
        bs = int(np.prod(b_shape))
        masks[layer_idx] = {
            'W': flat_mask[idx:idx + ws].reshape(w_shape),
            'b': flat_mask[idx + ws:idx + ws + bs].reshape(b_shape),
        }
        idx += ws + bs
        layer_idx += 1
        i += 2
    return masks


def apply_mask(model, masks):
    """Eq (5): w = w * m."""
    for fc_idx, layer in enumerate(model.fc_layers):
        if fc_idx in masks:
            layer.W *= masks[fc_idx]['W']
            layer.b *= masks[fc_idx]['b']
