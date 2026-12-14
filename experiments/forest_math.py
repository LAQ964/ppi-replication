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
import sys, time

out = Path(".")
Y, F = load("forest")
M = len(Y)
mu = Y.mean()
Z = NormalDist().inv_cdf(0.975)
assert M == 1596 and Y.sum() == 242
b = np.cov(Y, F)[0, 1] / F.var(ddof=1)


def avg(x):
    return x.mean(axis=1)


def cov(y, x):
    return avg((y - avg(y)[:, None]) * (x - avg(x)[:, None]))


def calc(y, x, u):
    n, N = x.shape[1], u.shape[1]
    q = N / (n + N)
    f = avg(x)
    d = avg(u) - f
    vx = x.var(1)
    vu = u.var(1)
    c = cov(y, x)
    den = n * vx + N * vu + n * q * d * d
    assert (den > 0).all()
    a = q * c * (n + N - 1) / den
    old = q * c * n / (n - 1) * (n + N) / den
    return dict(
        t=avg(y),
        d=d,
        vx=vx,
        vu=vu,
        c=c,
        free=a,
        old=old.clip(0, 1),
        vy=y.var(1),
        n=n,
        N=N,
        q=q,
    )


def pred(H, l, how="native"):
    n, N, q = H["n"], H["N"], H["q"]
    x, u, y, c = [H[k] for k in ["vx", "vu", "vy", "c"]]
    if how == "design":
        a = l / q
        v = q * (y - 2 * a * c + a * a * x) / (n - 1)
    else:
        j = int(how == "ddof1")
        v = (y - 2 * l * c + l * l * x) / (n - j) + l * l * u / (N - j)
    assert np.min(v) > -1e-11
    return np.array([H["t"] + l * H["d"] - mu, v.clip(0), np.broadcast_to(l, len(c))])


def save(name, t):
    p = out / (name + ".csv")
    t.to_csv(p.with_suffix(".part"), index=False)
    p.with_suffix(".part").replace(p)
    print(name, len(t), flush=True)


def se(a):
    return a.std(ddof=1) / np.sqrt(len(a))


def ratio(x, y):
    r = x.mean() / y.mean()
    return r, se(x - r * y) / y.mean()


def summary(data, refs, **meta):
    vals = {}
    rows = []
    for k, (e, v, l) in data.items():
        w = 2 * Z * np.sqrt(v)
        assert np.isfinite(e + v + l).all()
        vals[k] = [e**2, w, (abs(e) <= w / 2) * 1.0]
    for k, (err, v, l) in data.items():
        e, w, c = vals[k]
        row = dict(
            **meta,
            method=k,
            R=len(e),
            valid=len(e),
            bias=err.mean(),
            var=err.var(ddof=1),
            mse=e.mean(),
            width=w.mean(),
            cov=c.mean(),
            zero=(w == 0).mean(),
            below=(err < -w / 2).mean(),
            above=(err > w / 2).mean(),
            vhat=v.mean(),
            vcal=v.mean() / err.var(ddof=1),
            lam=l.mean(),
            lam_sd=l.std(),
            at0=(l == 0).mean(),
            at1=(l == 1).mean(),
            cov_se=se(c),
            bias_se=se(err),
            mse_se=se(e),
        )
        for ref in refs:
            if ref not in vals:
                continue
            r = dict(row, ref=ref)
            for field, X, Q in zip(["mse", "width", "cov"], vals[k], vals[ref]):
                r[field + "_diff"] = (X - Q).mean()
                r[field + "_diff_se"] = se(X - Q)
                if field != "cov" and Q.mean() > 0:
                    r[field + "_ratio"], r[field + "_ratio_se"] = ratio(X, Q)
            rows.append(r)
    return rows


def sample(g, n, N, a, split):
    if split:
        I = g.permuted(np.broadcast_to(np.arange(M), (a, M)), axis=1)
        return I[:, :n], I[:, n:]
    return g.integers(M, size=(a, n)), g.integers(M, size=(a, N))
