"""Common array operations. Rows represent MC replicates, columns observations."""

import os, json, hashlib, zlib
from pathlib import Path
from statistics import NormalDist
import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression

DATA = Path(__file__).resolve().parents[1] / "data"
REF = DATA / "reference"
POOLS = DATA / "pools"
MANIFEST = json.loads((DATA / "manifest.json").read_text())
Z = NormalDist().inv_cdf(0.975)
R = 6000


def arrays(name):
    path = POOLS / (name + ".npz")
    with np.load(path, allow_pickle=False) as f:
        result = dict(f)
    check(name, result)
    return result


def check(name, result):
    meta = MANIFEST[name]
    if set(result) != set(meta["fields"]):
        raise ValueError(name + " fields")
    for k, v in result.items():
        digest = hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
        if digest != meta["array_sha256"][k] or list(v.shape) != meta["shapes"][k]:
            raise ValueError(f"Input digest mismatch: {name}/{k}")


def load(name):
    a = arrays(name)
    return a["y"].astype(float), a["f"].astype(float)


def variance(x):
    return x.var(axis=1, ddof=1)


def centered(x):
    return x - x.mean(1, keepdims=True)


def interval(point, se):
    return np.column_stack((point, point - Z * se, point + Z * se))


def diagnostic(y, f, m, N):
    cf, cy = centered(f), centered(y)
    influence = 2 * cf * cy - (1 + m / N) * cf**2
    sd = np.sqrt(variance(influence) / y.shape[1])
    return interval(influence.sum(1) / (y.shape[1] - 1), sd), np.isfinite(sd) & (sd > 0)


def se(x):
    return np.std(x, ddof=1) / np.sqrt(len(x))


def ci_parts(ci, target):
    p, l, h = ci.T
    assert np.isfinite(ci).all() and (h >= l).all()
    return p - target, h - l, ((l <= target) & (target <= h)).astype(float)


def ratio(w, b):
    t = w.mean() / b.mean()
    return t, se(w - t * b) / b.mean()


def rng(*seed):
    return np.random.default_rng(zlib.crc32(str(seed).encode()) + 30704237)


def lane():
    return int(os.environ.get("PPI_LANE", 0))
