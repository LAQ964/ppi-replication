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

from scipy.stats import hypergeom
from collections import defaultdict
import sys

test = sys.argv[1] == "test"
lane = int(os.getenv("PPI_LANE", "0"))
R = 40 if test else 12000
z = NormalDist().inv_cdf(0.975)


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def run(j):
    s = j // 3
    m = [400, 100, 800][j % 3]
    Y, F = load(["galaxies", "galaxy"][s])
    M = len(Y)
    mu = Y.mean()
    I = np.array_split(np.argsort(F, kind="stable"), 10)
    sizes = np.array(list(map(len, I)))
    p = sizes / M * np.sqrt([np.mean(F[a] * (1 - F[a])) for a in I])

    def alloc(f):
        k = np.full(10, f)
        for _ in range(m - 10 * f):
            k[np.argmax(np.where(k < sizes, p / (k + 0.5), -1))] += 1
        assert k.sum() == m and (k <= sizes).all()
        return k

    quotas = {str(a): alloc(a) for a in [2, 5, 10, 20, 40] if 10 * a < m}
    quotas["prop"] = np.full(10, m // 10)
    assert quotas["2"].sum() == m
    rows = []
    results = {}
    detail = []
    for merge in [False, True]:
        groups = [np.concatenate(I[:6]), *I[6:]] if merge else I
        qs = (
            {"merge6": np.r_[quotas["2"][:6].sum(), quotas["2"][6:]]}
            if merge
            else quotas
        )
        acc = defaultdict(lambda: np.zeros((3, R)))
        V = defaultdict(float)
        for h, G in enumerate(groups):
            B = len(G)
            W = B / M
            y = Y[G]
            x = F[G]
            g = np.random.default_rng(
                [287631, j, h if not merge else (h + 5 if h else 20)]
            )
            for nm, ks in qs.items():
                k = ks[h]
                factor = W**2 * (1 / k - 1 / B)
                for key, a in [("label", y), ("resid", y - x)]:
                    V[nm, key] += factor * a.var(ddof=1)
                detail.append(
                    dict(
                        s=s,
                        m=m,
                        rule=nm,
                        layer=h + 1,
                        size=B,
                        k=k,
                        pos=int(y.sum()),
                        p0=hypergeom.pmf(0, B, int(y.sum()), k),
                        var=factor * y.var(ddof=1),
                        var_res=factor * (y - x).var(ddof=1),
                    )
                )
            for a in range(0, R, 80):
                count = min(80, R - a)
                P = g.permuted(np.broadcast_to(np.arange(B), (count, B)), axis=1)
                for nm, ks in qs.items():
                    k = ks[h]
                    f = x[P[:, :k]]
                    b = y[P[:, :k]]
                    beta = (
                        (
                            (f - f.mean(1, keepdims=True))
                            * (b - b.mean(1, keepdims=True))
                        ).mean(1)
                        / x.var(ddof=1)
                        if x.var() > 1e-12
                        else np.zeros(count)
                    )
                    for key, l in [
                        ("label", 0.0),
                        ("resid", 1.0),
                        ("tuned", beta.clip(0, 1)),
                    ]:
                        r = b - f * np.asarray(l).reshape(-1, 1)
                        D = acc[nm, key][:, a : a + count]
                        D[0] += W * (r.mean(1) + x.mean() * l)
                        D[1] += W * W * (1 / k - 1 / B) * r.var(1, ddof=1)
                        if h < (1 if merge else 6):
                            D[2] += b.sum(1)
        for (nm, k), (t, v, pcount) in acc.items():
            e = t - mu
            w = 2 * z * np.sqrt(v)
            c = (abs(e) <= w / 2) * 1.0
            results[nm, k] = [e, w, c, v, pcount, V.get((nm, k), np.nan), qs[nm]]
    for (nm, k), (e, w, c, v, pcount, true, ks) in results.items():
        a, b, d, *_ = results["prop", k]
        hit = (
            (abs(e) <= z * np.sqrt(true)) * 1.0 if k != "tuned" else np.full(R, np.nan)
        )
        assert np.isfinite(e + w).all()
        rows.append(
            dict(
                pool=s,
                m=m,
                R=R,
                rule=nm,
                method=k,
                quota="/".join(map(str, ks)),
                bias=e.mean(),
                mse=(e**2).mean(),
                se_mse=se(e**2),
                design_var=true,
                mean_var=v.mean(),
                median_var=np.median(v),
                width=w.mean(),
                coverage=c.mean(),
                se_coverage=se(c),
                below=(e < -w / 2).mean(),
                above=(e > w / 2).mean(),
                cover_known=hit.mean(),
                low_no_pos=(pcount == 0).mean(),
                cov_diff_prop=(c - d).mean(),
                se_diff=se(c - d),
                mse_diff_prop=(e**2 - a**2).mean(),
                se_mse_diff=se(e**2 - a**2),
                width_ratio_prop=w.mean() / b.mean(),
            )
        )
    print(s, m, len(rows))
    if not test:
        pd.DataFrame(rows).to_csv(f"strata{j}.csv", index=False)
        pd.DataFrame(detail).to_csv(f"detail{j}.csv", index=False)


for j in range(6) if test else [lane]:
    run(j)
