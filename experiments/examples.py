"""Recreate Table 6.1 (one draw) and the paired overlap check for Table 5.7."""

import numpy as np
from pathlib import Path
import csv, json, sys

D = Path(__file__).resolve().parents[1] / "data"
z = 1.959963984540054


def pool(name):
    with np.load(D / "pools" / (name + ".npz")) as p:
        return p["y"], p["f"]


def m(a):
    return a.mean(axis=-1)


def s(a):
    return a.std(axis=-1, ddof=1)


def diag(y, f, N, eta=0):
    n = y.shape[-1]
    x = f - m(f)[..., None]
    b = y - m(y)[..., None]
    h = 2 * x * b - (1 + n / N) * x * x - eta * (2 - eta) * b * b
    d = h.sum(-1) / (n - 1)
    se = s(h) / np.sqrt(n)
    return d, d - z * se, d + z * se, se


def bank():
    y, f = pool("bank")
    g = np.random.default_rng(20261214)
    i = g.integers(len(y), size=400)
    u = f[g.integers(len(y), size=6400)]
    for w in (0, 1):
        r = y[i] - w * f[i]
        a = m(r) + w * m(u)
        h = z * np.sqrt(s(r) ** 2 / 400 + w * w * s(u) ** 2 / 6400)
        print("interval", w, a, a - h, a + h)
    records = json.loads((D / "reference/companion_digits.json").read_text())["6.1"]
    for row in records:
        eta = float(row[0]) / 100
        ref = list(map(float, row[1:5]))
        d, l, h, se = diag(y[i], f[i], 6400, eta)
        true = (1 - eta) ** 2 * y.var() - (y - f).var() - f.var() / 16
        print("eta", eta, d, l, h, se, true)
        assert np.allclose([d, l, h, true], ref, atol=0.00005, rtol=0)


def overlap(R, seed):
    Y, F = pool("pulsar")
    n = 80
    N = 1280
    g = np.random.default_rng(seed)
    g2 = np.random.default_rng([44121, 20261214, R])
    values = {k: [] for k in range(0, 81, 20)}
    for _ in range(R // 80):
        i = g.integers(len(Y), size=(80, n))
        u = F[g.integers(len(Y), size=(80, N))]
        j = g2.integers(len(Y), size=(80, n))
        e = Y[i] - F[i]
        err = m(u) + m(e) - m(Y)
        se = np.sqrt(s(u) ** 2 / N + s(e) ** 2 / n)
        for k, v in values.items():
            idx = np.concatenate([i[:, :k], j[:, k:]], 1)
            _, lo, _, sd = diag(Y[idx], F[idx], N)
            take = (lo > 0) & (sd > 0)
            v.append(np.column_stack([err[take], se[take]]))
    with open(D / "reference" / f"control{R}.csv") as stream:
        saved = {r["group"]: r for r in csv.DictReader(stream)}
    for k, v in values.items():
        err, se = np.concatenate(v).T
        val = [
            len(err),
            m(err),
            s(err),
            m(se),
            m(abs(err) <= z * se),
            (err > z * se).sum(),
            (err < -z * se).sum(),
        ]
        print(R, k, *val)
        assert np.allclose(
            val,
            [
                float(saved[str(k)][x])
                for x in ("total", "bias", "sd", "meanSE", "cover", "hi", "lo")
            ],
            rtol=0,
            atol=1e-10,
        )


if __name__ == "__main__":
    bank()
    overlap(12000, [133091, 0, 80, 1280])
    if "--full" in sys.argv:
        overlap(120000, [20261214, 195, 80])
