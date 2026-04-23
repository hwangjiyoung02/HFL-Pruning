"""
Dataset loading for HFL pruning experiments.

Loads real FashionMNIST (or MNIST) from local IDX files or downloads
from the official S3 bucket if not found.  Falls back to a synthetic
dataset when the requested name is 'cifar10' (no IDX source available).
"""
import gzip
import os
import struct
import urllib.request

import numpy as np

# Prefer the Keras cache; fall back to a project-local directory.
_KERAS_CACHE = os.path.expanduser('~/.keras/datasets/fashion-mnist')
_LOCAL_CACHE = os.path.join(os.path.dirname(__file__), 'data', 'fashion-mnist')

_FMNIST_BASE = 'http://fashion-mnist.s3-website.eu-west-1.amazonaws.com/'
_MNIST_BASE  = 'http://yann.lecun.com/exdb/mnist/'

_FILES = {
    'fmnist': {
        'train_images': 'train-images-idx3-ubyte.gz',
        'train_labels': 'train-labels-idx1-ubyte.gz',
        'test_images':  't10k-images-idx3-ubyte.gz',
        'test_labels':  't10k-labels-idx1-ubyte.gz',
        'base_url':     _FMNIST_BASE,
    },
    'mnist': {
        'train_images': 'train-images-idx3-ubyte.gz',
        'train_labels': 'train-labels-idx1-ubyte.gz',
        'test_images':  't10k-images-idx3-ubyte.gz',
        'test_labels':  't10k-labels-idx1-ubyte.gz',
        'base_url':     _MNIST_BASE,
    },
}


def _find_or_download(filename, base_url, cache_dirs):
    """Return path to *filename*, downloading if necessary."""
    for d in cache_dirs:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    # download into the first writable cache dir
    dest_dir = cache_dirs[-1]
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, filename)
    url = base_url + filename
    print(f'  Downloading {url} …')
    urllib.request.urlretrieve(url, dest)
    return dest


def _read_images(path):
    with gzip.open(path, 'rb') as f:
        magic, n, rows, cols = struct.unpack('>IIII', f.read(16))
        assert magic == 2051, f'Bad magic {magic}'
        buf = f.read(n * rows * cols)
    imgs = np.frombuffer(buf, dtype=np.uint8).reshape(n, rows, cols).astype(np.float32)
    return imgs / 255.0


def _read_labels(path):
    with gzip.open(path, 'rb') as f:
        magic, n = struct.unpack('>II', f.read(8))
        assert magic == 2049, f'Bad magic {magic}'
        buf = f.read(n)
    return np.frombuffer(buf, dtype=np.uint8).astype(np.int64)


def _load_mnist_npz():
    """Load MNIST from the Keras-format npz file."""
    npz_path = os.path.expanduser('~/.keras/datasets/mnist.npz')
    d = np.load(npz_path)
    X_tr = d['x_train'].astype(np.float32) / 255.0
    y_tr = d['y_train'].astype(np.int64)
    X_te = d['x_test'].astype(np.float32) / 255.0
    y_te = d['y_test'].astype(np.int64)
    return X_tr, y_tr, X_te, y_te


def _load_idx(name):
    """Load train/test arrays for 'fmnist' or 'mnist'."""
    # MNIST: prefer the npz already in the Keras cache
    if name == 'mnist':
        npz_path = os.path.expanduser('~/.keras/datasets/mnist.npz')
        if os.path.exists(npz_path):
            return _load_mnist_npz()

    spec = _FILES[name]
    cache_dirs = [_KERAS_CACHE, _LOCAL_CACHE]

    paths = {k: _find_or_download(spec[k], spec['base_url'], cache_dirs)
             for k in ('train_images', 'train_labels', 'test_images', 'test_labels')}

    X_tr = _read_images(paths['train_images'])   # (60000, 28, 28)
    y_tr = _read_labels(paths['train_labels'])   # (60000,)
    X_te = _read_images(paths['test_images'])    # (10000, 28, 28)
    y_te = _read_labels(paths['test_labels'])    # (10000,)
    return X_tr, y_tr, X_te, y_te


def _synthetic(name, n_train, n_test, seed, img_size):
    """Fallback synthetic dataset (used for cifar10 or when IDX unavailable)."""
    np.random.seed(seed)
    n_classes = 10
    noise = {'mnist': 0.25, 'fmnist': 0.45, 'cifar10': 0.70}.get(name, 0.45)
    sep   = {'mnist': 2.5,  'fmnist': 1.5,  'cifar10': 0.8 }.get(name, 1.5)

    prototypes = []
    for c in range(n_classes):
        rng = np.random.RandomState(seed + c * 137)
        p = np.zeros((img_size, img_size), dtype=np.float32)
        for _ in range(3 + c % 3):
            cx, cy = rng.randint(2, img_size - 2, 2)
            sig = rng.uniform(1.5, 3.0)
            amp = rng.uniform(0.5, 1.0) * sep
            yy, xx = np.mgrid[0:img_size, 0:img_size]
            p += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig ** 2))
        prototypes.append(p)

    def _gen(n, offset):
        rng = np.random.RandomState(seed + offset)
        X = np.zeros((n, img_size, img_size), dtype=np.float32)
        y = np.zeros(n, dtype=np.int64)
        for i in range(n):
            c = i % n_classes
            y[i] = c
            img = prototypes[c] + rng.randn(img_size, img_size).astype(np.float32) * noise
            sy, sx = rng.randint(-1, 2, 2)
            img = np.roll(np.roll(img, sy, 0), sx, 1)
            X[i] = np.clip(img, 0, None)
        perm = rng.permutation(n)
        return X[perm], y[perm]

    X_tr, y_tr = _gen(n_train, 0)
    X_te, y_te = _gen(n_test, 999999)
    vmax = max(X_tr.max(), X_te.max(), 1e-6)
    return X_tr / vmax, y_tr, X_te / vmax, y_te


def generate_dataset(name='fmnist', n_train=50000, n_test=10000, seed=42, img_size=28):
    """
    Returns (X_tr, y_tr, X_te, y_te) with X shaped (N, 1, H, W), float32 in [0,1].

    For fmnist/mnist the real IDX files are used (n_train/n_test are used as
    upper bounds; the full split sizes are 60 000 / 10 000).
    For cifar10 a synthetic dataset is returned.
    """
    rng = np.random.RandomState(seed)

    if name in ('fmnist', 'mnist'):
        X_tr_all, y_tr_all, X_te_all, y_te_all = _load_idx(name)

        # subsample if requested
        if n_train < len(X_tr_all):
            idx = rng.choice(len(X_tr_all), n_train, replace=False)
            X_tr_all, y_tr_all = X_tr_all[idx], y_tr_all[idx]
        if n_test < len(X_te_all):
            idx = rng.choice(len(X_te_all), n_test, replace=False)
            X_te_all, y_te_all = X_te_all[idx], y_te_all[idx]

        # add channel dim: (N,28,28) → (N,1,28,28)
        X_tr = X_tr_all[:, np.newaxis, :, :]
        X_te = X_te_all[:, np.newaxis, :, :]

        # center-crop to requested size if different from native 28x28
        if img_size != 28:
            h = X_tr.shape[-1]
            s = (h - img_size) // 2
            X_tr = X_tr[:, :, s:s + img_size, s:s + img_size]
            X_te = X_te[:, :, s:s + img_size, s:s + img_size]

        return X_tr, y_tr_all, X_te, y_te_all

    else:
        # cifar10 or unknown: synthetic fallback
        X_tr, y_tr, X_te, y_te = _synthetic(name, n_train, n_test, seed, img_size)
        X_tr = X_tr[:, np.newaxis, :, :]
        X_te = X_te[:, np.newaxis, :, :]
        return X_tr, y_tr, X_te, y_te


def partition_iid(X, y, num_devices, seed=42):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    chunk = len(X) // num_devices
    return [(X[i * chunk:(i + 1) * chunk], y[i * chunk:(i + 1) * chunk])
            for i in range(num_devices)]


def partition_noniid(X, y, num_devices, classes_per_device=2, seed=42):
    rng = np.random.RandomState(seed)
    nc = len(np.unique(y))
    dev_data = [[] for _ in range(num_devices)]
    for c in range(nc):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        devs = [d for d in range(num_devices)
                if c in [(d * classes_per_device + j) % nc for j in range(classes_per_device)]]
        if not devs:
            devs = [c % num_devices]
        per = len(idx) // len(devs)
        for di, d in enumerate(devs):
            s = di * per
            e = s + per if di < len(devs) - 1 else len(idx)
            dev_data[d].extend(idx[s:e].tolist())
    result = []
    for indices in dev_data:
        arr = np.array(indices)
        rng.shuffle(arr)
        result.append((X[arr], y[arr]))
    return result
