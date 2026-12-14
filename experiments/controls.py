"""Change of response functional with one fitted regression forest. Independent resampling."""

from common import (
    np,
    pd,
    os,
    NormalDist,
    load,
    arrays,
    MANIFEST,
    isotonic_regression,
    Path,
)

from collections import defaultdict
from scipy.optimize import isotonic_regression

Z = NormalDist().inv_cdf(0.975)
lane = int(os.environ["PPI_LANE"])
tag = ["power", "bike", "material", "wine", "census"][lane // 3]
n = [80, 400, 1600][lane % 3]
N = n * 16
q = N / (n + N)
R = 3000
d = arrays(tag)
sha = MANIFEST[tag]["source_sha256"]
A = d["y"].astype(float)
S = d["f_forest"].astype(float)
print(tag, n, len(A), d["cuts"], sha)


def mono(x, y, t):
    idx = np.argsort(x)
    a, j, w = np.unique(x[idx], return_index=True, return_counts=True)
    return np.interp(
        t, a, isotonic_regression(np.add.reduceat(y[idx], j) / w, weights=w).x
    )


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def rat(a, b):
    r = a.mean() / b.mean()
    return r, se(a - b * r) / b.mean()


rows = []
for k in [-1, *range(len(d["cuts"]))]:
    c = np.nan if k == -1 else d["cuts"][k]
    if k == -1:
        Y = A
        scores = {"mean": S}
    else:
        Y = (A <= c) * 1.0
        scores = {"mean": -S, "cdf": d["cdf"][k].astype(float)}
        assert scores["cdf"].min() >= 0 and scores["cdf"].max() <= 1
    if not Y.var() > 0:
        raise ValueError("degenerate outcome")
    mu = Y.mean()
    V = Y.var()
    cases = defaultdict(list)
    V0 = {}
    for key, F in scores.items():
        V0[key] = 1 - q * np.corrcoef(F, Y)[0, 1] ** 2
    g = np.random.default_rng(818510 + lane)
    for _ in range(R // 30):
        L = g.integers(len(Y), size=(30, n))
        U = g.integers(len(Y), size=(30, N))
        store = defaultdict(list)
        for f in range(2):
            a = np.split(L, 2, axis=1)[1 - f]
            b = np.split(L, 2, axis=1)[f]
            u = np.split(U, 2, axis=1)[f]

            def push(nm, h, h0):
                r = Y[b] - q * h
                store[nm].append(
                    (
                        r.mean(1) + q * h0.mean(1),
                        r.var(1, ddof=1) / b.shape[1]
                        + q * q * h0.var(1, ddof=1) / u.shape[1],
                    )
                )

            push("label", np.zeros_like(b), np.zeros_like(u))
            for key, F in scores.items():
                x = F[a]
                y = Y[a]
                t = F[b]
                v = F[u]
                dx = x - x.mean(1, keepdims=True)
                vx = (dx * dx).sum(1)
                beta = np.divide(
                    (dx * (y - y.mean(1, keepdims=True))).sum(1),
                    vx,
                    out=np.zeros(len(y)),
                    where=vx > 1e-14,
                )
                push(key + "_line", beta[:, None] * t, beta[:, None] * v)
                zz = np.array(
                    [mono(r, s, j) for r, s, j in zip(x, y, np.hstack([t, v]))]
                )
                push(key + "_iso", zz[:, : b.shape[1]], zz[:, b.shape[1] :])
                if k >= 0 and key == "mean":
                    intercept = y.mean(1) - beta * x.mean(1)
                    push(
                        "clipped",
                        (intercept[:, None] + beta[:, None] * t).clip(0, 1),
                        (intercept[:, None] + beta[:, None] * v).clip(0, 1),
                    )
                    push("step", (t >= -c) * 1.0, (v >= -c) * 1.0)
                if key == "cdf" or k == -1:
                    push(key + "_fixed", t, v)
        for nm, r in store.items():
            (e, v), (e2, v2) = r
            cases[nm].append(np.stack([(e + e2) / 2 - mu, Z * np.sqrt(v + v2) / 2]))
    stats = {}
    for nm, h in cases.items():
        e, w = np.hstack(h)
        assert len(e) == R and np.isfinite(e + w).all()
        stats[nm] = (e**2, w * 2, (np.abs(e) <= w).astype(float), e)
    for nm, (e, w, C, bias) in stats.items():
        for ref in dict.fromkeys(["mean_line", "label", "mean_iso"]):
            a, b, B, _ = stats[ref]
            m, sm = rat(e, a)
            r, sr = rat(w, b)
            rows.append(
                dict(
                    data=tag,
                    cutid=k,
                    cut=c,
                    truth=mu,
                    n=n,
                    N=N,
                    R=R,
                    method=nm,
                    ref=ref,
                    scaled_mse=n * e.mean() / V,
                    bias=bias.mean(),
                    width=w.mean(),
                    coverage=C.mean(),
                    cover_se=se(C),
                    delta_cov=(C - B).mean(),
                    dc_se=se(C - B),
                    ratio_mse=m,
                    se_mse=sm,
                    ratio_width=r,
                    se_width=sr,
                    ideal_line=V0.get(nm.split("_")[0], 1),
                    sha=sha,
                )
            )
    print(k, len(rows), flush=True)
pd.DataFrame(rows).to_csv(f"extra5_{lane}.csv", index=False)
