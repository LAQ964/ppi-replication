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
import sys

test = sys.argv[1] == "test"
job = int(os.getenv("PPI_LANE", "0"))
Z = NormalDist().inv_cdf(0.975)
out = Path(".")


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def rat(x, y):
    r = x.mean() / y.mean()
    return r, se(x - r * y) / y.mean()


def iso(x, y, t):
    i = np.argsort(x)
    v, j, w = np.unique(x[i], return_index=True, return_counts=True)
    return np.interp(
        t, v, isotonic_regression(np.add.reduceat(y[i], j) / w, weights=w).x
    )


def run(lane):
    name = ["power", "bike", "material", "wine", "census"][lane % 5]
    n = [400, 80][lane // 5]
    N = 16 * n
    q = N / (n + N)
    R = 20 if test else 5000
    d = arrays(name)
    X = d["f_forest"].astype(float)
    A = d["y"].astype(float)
    g = np.random.default_rng([231383, lane])
    store = defaultdict(list)
    meta = {}
    for k in [-1, 1]:
        y = A if k < 0 else (A <= d["cuts"][k]) * 1.0
        x = X if k < 0 else -X
        meta[k] = (x, y, np.nan if k < 0 else d["cuts"][k])
    for step in range(0, R, 20):
        I = g.integers(len(X), size=(20, n))
        J = g.integers(len(X), size=(20, N))
        for k, (x, y, c) in meta.items():
            folds = defaultdict(list)
            for j in range(2):
                a, b = np.split(I, 2, axis=1)[:: 1 if j == 0 else -1]
                u = np.split(J, 2, axis=1)[j]
                T = x[a]
                Y = y[a]
                dx = T - T.mean(1, keepdims=True)
                ss = (dx**2).sum(1)
                beta = np.divide(
                    (dx * (Y - Y.mean(1, keepdims=True))).sum(1),
                    ss,
                    out=np.zeros(20),
                    where=ss > 1e-14,
                )
                t = np.hstack([x[b], x[u]])
                line = Y.mean(1, keepdims=True) + beta[:, None] * (
                    t - T.mean(1, keepdims=True)
                )
                h = {
                    "label": np.zeros_like(t),
                    "line": line,
                    "iso": np.array([iso(v, w, z) for v, w, z in zip(T, Y, t)]),
                }
                if k >= 0:
                    h.update(
                        clipped=line.clip(0, 1),
                        step=(t >= -c) * 1.0,
                        leaf=d["cdf"][k][np.hstack([b, u])].astype(float),
                    )
                for key, s in h.items():
                    r = y[b] - q * s[:, : n // 2]
                    v = q * s[:, n // 2 :]
                    folds[key].append(
                        (
                            r.mean(1) + v.mean(1),
                            r.var(1, ddof=1) * 2 / n + v.var(1, ddof=1) * 2 / N,
                        )
                    )
            for key, parts in folds.items():
                (t, v), (t2, v2) = parts
                store[k, key].append(
                    np.array([(t + t2) / 2 - y.mean(), Z * np.sqrt(v + v2)])
                )
    rows = []
    change = {}
    for k, (x, y, c) in meta.items():
        r = {key: np.hstack(a) for (i, key), a in store.items() if i == k}
        change[k] = (r["line"][0] ** 2 - r["iso"][0] ** 2) * n / y.var()
        for key, (e, w) in r.items():
            assert len(e) == R and np.isfinite(e + w).all()
            for ref in ["line", "iso", "label"]:
                e0, w0 = r[ref]
                m, ms = rat(e * e, e0 * e0)
                v, vs = rat(w, w0)
                C = (abs(e) <= w / 2) * 1.0
                C0 = (abs(e0) <= w0 / 2) * 1.0
                rows.append(
                    dict(
                        data=name,
                        n=n,
                        N=N,
                        R=R,
                        task="mean" if k < 0 else "threshold",
                        cut=c,
                        method=key,
                        ref=ref,
                        mse_ratio=m,
                        se_mse=ms,
                        width_ratio=v,
                        se_width=vs,
                        coverage=C.mean(),
                        se_cover=se(C),
                        cover_diff=(C - C0).mean(),
                        se_diff=se(C - C0),
                        bias=e.mean(),
                        width=w.mean(),
                        norm_mse=n * np.mean(e**2) / y.var(),
                    )
                )
    dif = change[1] - change[-1]
    print(name, n, "paired change", dif.mean(), se(dif))
    if not test:
        pd.DataFrame(rows).assign(change=dif.mean(), change_se=se(dif)).to_csv(
            out / f"recheck{lane}.csv", index=False
        )


for lane in range(10) if test else [job]:
    run(lane)
