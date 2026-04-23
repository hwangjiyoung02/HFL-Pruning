"""
Minimal numpy-based neural network library.
Conv2D, MaxPool2D, ReLU, Linear, CrossEntropyLoss, SGD.
MaxPool uses reshape trick for speed.
"""
import numpy as np


def im2col(input_data, filter_h, filter_w, stride=1, pad=0):
    N, C, H, W = input_data.shape
    out_h = (H + 2*pad - filter_h) // stride + 1
    out_w = (W + 2*pad - filter_w) // stride + 1
    img = np.pad(input_data, [(0,0),(0,0),(pad,pad),(pad,pad)], 'constant')
    col = np.zeros((N, C, filter_h, filter_w, out_h, out_w), dtype=input_data.dtype)
    for y in range(filter_h):
        y_max = y + stride*out_h
        for x in range(filter_w):
            x_max = x + stride*out_w
            col[:, :, y, x, :, :] = img[:, :, y:y_max:stride, x:x_max:stride]
    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N*out_h*out_w, -1)
    return col


def col2im(col, input_shape, filter_h, filter_w, stride=1, pad=0):
    N, C, H, W = input_shape
    out_h = (H + 2*pad - filter_h) // stride + 1
    out_w = (W + 2*pad - filter_w) // stride + 1
    col = col.reshape(N, out_h, out_w, C, filter_h, filter_w).transpose(0, 3, 4, 5, 1, 2)
    img = np.zeros((N, C, H + 2*pad + stride - 1, W + 2*pad + stride - 1), dtype=col.dtype)
    for y in range(filter_h):
        y_max = y + stride*out_h
        for x in range(filter_w):
            x_max = x + stride*out_w
            img[:, :, y:y_max:stride, x:x_max:stride] += col[:, :, y, x, :, :]
    return img[:, :, pad:H+pad, pad:W+pad]


class Conv2D:
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, pad=0):
        self.stride = stride
        self.pad = pad
        scale = np.sqrt(2.0 / (in_ch * kernel_size * kernel_size))
        self.W = np.random.randn(out_ch, in_ch, kernel_size, kernel_size).astype(np.float32) * scale
        self.b = np.zeros(out_ch, dtype=np.float32)
        self.dW = None; self.db = None; self._cache = None

    def forward(self, x):
        FN, C, FH, FW = self.W.shape
        N = x.shape[0]; H = x.shape[2]; Win = x.shape[3]
        out_h = (H + 2*self.pad - FH) // self.stride + 1
        out_w = (Win + 2*self.pad - FW) // self.stride + 1
        col = im2col(x, FH, FW, self.stride, self.pad)
        col_W = self.W.reshape(FN, -1).T
        out = (col @ col_W + self.b).reshape(N, out_h, out_w, -1).transpose(0,3,1,2)
        self._cache = (x, col, col_W)
        return out

    def backward(self, dout):
        x, col, col_W = self._cache
        FN = self.W.shape[0]; C = self.W.shape[1]; FH = self.W.shape[2]; FW = self.W.shape[3]
        dr = dout.transpose(0,2,3,1).reshape(-1, FN)
        self.db = dr.sum(axis=0)
        self.dW = (col.T @ dr).T.reshape(self.W.shape)
        dx = col2im(dr @ col_W.T, x.shape, FH, FW, self.stride, self.pad)
        return dx

    def num_weights(self):
        return self.W.size + self.b.size


class MaxPool2D:
    def __init__(self, pool_size=2, stride=2):
        self.ps = pool_size; self.stride = stride; self._cache = None

    def forward(self, x):
        N, C, H, W = x.shape
        oh = H // self.stride; ow = W // self.stride
        xr = x.reshape(N, C, oh, self.ps, ow, self.ps)
        out = xr.max(axis=(3,5))
        mask = (xr == out[:,:,:,None,:,None])
        self._cache = (x.shape, mask)
        return out

    def backward(self, dout):
        xshape, mask = self._cache
        de = dout[:,:,:,None,:,None]
        dx = (mask * de)
        cnt = mask.sum(axis=(3,5), keepdims=True).clip(1, None)
        dx = (dx / cnt).reshape(xshape)
        return dx


class ReLU:
    def __init__(self): self._m = None
    def forward(self, x):
        self._m = (x > 0).astype(x.dtype)
        return x * self._m
    def backward(self, d): return d * self._m


class Linear:
    def __init__(self, inf, outf):
        self.in_features = inf; self.out_features = outf
        self.W = np.random.randn(inf, outf).astype(np.float32) * np.sqrt(2.0/inf)
        self.b = np.zeros(outf, dtype=np.float32)
        self.dW = None; self.db = None; self._x = None

    def forward(self, x):
        self._x = x
        return x @ self.W + self.b

    def backward(self, d):
        self.dW = self._x.T @ d
        self.db = d.sum(axis=0)
        return d @ self.W.T

    def num_weights(self):
        return self.W.size + self.b.size


class Flatten:
    def __init__(self): self._s = None
    def forward(self, x):
        self._s = x.shape
        return x.reshape(x.shape[0], -1)
    def backward(self, d): return d.reshape(self._s)


class CrossEntropyLoss:
    def __init__(self): self._c = None
    def forward(self, logits, targets):
        N = logits.shape[0]
        s = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(s)
        p = e / e.sum(axis=1, keepdims=True)
        self._c = (p, targets, N)
        return -np.mean(np.log(np.clip(p[np.arange(N), targets], 1e-10, 1.0)))
    def backward(self):
        p, t, N = self._c
        d = p.copy(); d[np.arange(N), t] -= 1; d /= N
        return d


class SGD:
    def __init__(self, params_list, lr=0.001):
        self.params_list = params_list; self.lr = lr
    def step(self, masks=None):
        for i, layer in enumerate(self.params_list):
            if hasattr(layer, 'dW') and layer.dW is not None:
                gW = layer.dW; gb = layer.db
                if masks is not None and i in masks:
                    gW = gW * masks[i]['W']; gb = gb * masks[i]['b']
                layer.W -= self.lr * gW
                layer.b -= self.lr * gb
