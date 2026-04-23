"""
CNN model for HFL pruning.
Paper Sec VI: Conv1-Pool-Conv2-Pool-FC1-FC2.
Only FC layers are pruned (paper Sec III-A).

Full-mode: exact paper architecture (1x28x28 input).
Fast-mode: smaller version for numpy CPU (1x16x16 input).
"""
import numpy as np
from nn_numpy import Conv2D, MaxPool2D, ReLU, Linear, Flatten, CrossEntropyLoss, SGD


class HFLCNN:
    def __init__(self, seed=42, fast_mode=True):
        np.random.seed(seed)
        self.fast_mode = fast_mode
        if fast_mode:
            self.img_size = 16
            self.conv1 = Conv2D(1, 8, kernel_size=3, stride=1, pad=1)
            self.relu1 = ReLU()
            self.pool1 = MaxPool2D(2, 2)
            self.conv2 = Conv2D(8, 16, kernel_size=3, stride=1, pad=1)
            self.relu2 = ReLU()
            self.pool2 = MaxPool2D(2, 2)
            self.flatten = Flatten()
            self.fc1 = Linear(16 * 4 * 4, 32)
            self.relu3 = ReLU()
            self.fc2 = Linear(32, 10)
        else:
            self.img_size = 28
            self.conv1 = Conv2D(1, 32, kernel_size=5, stride=1, pad=2)
            self.relu1 = ReLU()
            self.pool1 = MaxPool2D(2, 2)
            self.conv2 = Conv2D(32, 64, kernel_size=5, stride=1, pad=2)
            self.relu2 = ReLU()
            self.pool2 = MaxPool2D(2, 2)
            self.flatten = Flatten()
            self.fc1 = Linear(3136, 8)
            self.relu3 = ReLU()
            self.fc2 = Linear(8, 10)

        self.loss_fn = CrossEntropyLoss()
        self.layers = [self.conv1, self.relu1, self.pool1,
                       self.conv2, self.relu2, self.pool2,
                       self.flatten, self.fc1, self.relu3, self.fc2]
        self.trainable = [self.conv1, self.conv2, self.fc1, self.fc2]
        self.fc_layers = [self.fc1, self.fc2]

    @property
    def W_conv(self):
        return self.conv1.num_weights() + self.conv2.num_weights()

    @property
    def W_fully(self):
        return self.fc1.num_weights() + self.fc2.num_weights()

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def compute_loss(self, x, y):
        logits = self.forward(x)
        loss = self.loss_fn.forward(logits, y)
        return loss, logits

    def train_step(self, x, y, lr=0.001, masks=None):
        """Eq (8): w^{t+1} = w^t - eta * grad * mask."""
        loss, _ = self.compute_loss(x, y)
        grad = self.loss_fn.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        sgd_masks = None
        if masks is not None:
            sgd_masks = {}
            for i, layer in enumerate(self.trainable):
                if layer in self.fc_layers:
                    fc_idx = self.fc_layers.index(layer)
                    if fc_idx in masks:
                        sgd_masks[i] = masks[fc_idx]
        opt = SGD(self.trainable, lr=lr)
        opt.step(sgd_masks)
        return loss

    def get_state(self):
        s = {}
        for i, layer in enumerate(self.trainable):
            s[f'layer_{i}_W'] = layer.W.copy()
            s[f'layer_{i}_b'] = layer.b.copy()
        return s

    def set_state(self, state):
        for i, layer in enumerate(self.trainable):
            layer.W = state[f'layer_{i}_W'].copy()
            layer.b = state[f'layer_{i}_b'].copy()

    def get_fc_weights_flat(self):
        parts = []
        for layer in self.fc_layers:
            parts.append(layer.W.flatten())
            parts.append(layer.b.flatten())
        return np.concatenate(parts)

    def set_fc_weights_flat(self, flat):
        idx = 0
        for layer in self.fc_layers:
            ws = layer.W.size
            layer.W = flat[idx:idx + ws].reshape(layer.W.shape).copy()
            idx += ws
            bs = layer.b.size
            layer.b = flat[idx:idx + bs].copy()
            idx += bs

    def get_fc_mask_shapes(self):
        shapes = []
        for layer in self.fc_layers:
            shapes.append(('W', layer.W.shape))
            shapes.append(('b', layer.b.shape))
        return shapes


def copy_model(model):
    m = HFLCNN(seed=0, fast_mode=model.fast_mode)
    m.set_state(model.get_state())
    return m
