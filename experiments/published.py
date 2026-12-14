"""Table 5.1. Replicate six estimators with the published random partitions."""

from common import DATA, np, pd, NormalDist, load, isotonic_regression, lane

names = ["forest", "galaxies", "census_income"]
from sklearn.isotonic import IsotonicRegression


def iso(x, y, bs=10):
    # Do not replace quicksort by stable sort. Ties affect the block averages.
    idx = np.argsort(x, kind="quicksort")
    bins = np.split(idx, np.arange(bs, len(x) - bs + 1, bs))
    a = np.array([x[j].mean() for j in bins])
    b = np.array([y[j].mean() for j in bins])
    w = np.array([len(j) for j in bins], float)
    return (
        IsotonicRegression(y_min=y.min(), y_max=y.max(), out_of_bounds="clip")
        .fit(a, b, sample_weight=w)
        .predict
    )


def stat(e, w, z):
    return [e.mean(), np.mean(e**2), np.mean(np.abs(e) <= w / 2), w.mean()]


def replay(name):
    d = pd.read_csv(DATA / "published.csv").query("dataset_name==@name")
    Y, X = load(name)
    M = len(X)
    mu = Y.mean()
    print(name, M, mu, X.mean(), X.min(), X.max(), np.corrcoef(Y, X)[0, 1])
    F, C = np.unique(X, return_counts=True)
    v = X.var(ddof=1)
    assert np.isclose(mu, d.true_theta.iloc[0])
    rng = np.random.default_rng(20260411)
    out = []
    vs = []
    for n in sorted(d.n_labeled.unique()):
        N = M - n
        q = N / M
        z = NormalDist().inv_cdf(1 - d.alpha.iloc[0] / 2)
        store = {}
        assert N == d.query("n_labeled==@n").n_unlabeled.iloc[0]
        for r in range(500):
            i = rng.permutation(M)[:n]
            x = X[i]
            y = Y[i]
            m = x.mean()
            t = y.mean()
            cov = (x - m) @ (y - t) / n

            def put(k, xl, H, a):
                b = (C @ H - xl.sum()) / N
                u = (C @ (H**2) - xl @ xl) / N - b * b
                se = np.sqrt((y - a * xl).var() / n + a * a * max(0, u) / N)
                store.setdefault(k, []).append(
                    (t + a * (b - xl.mean()) - mu, 2 * z * se)
                )

            for k, a in [
                ("classical", 0.0),
                ("ppi", 1.0),
                ("aipw", q),
                ("ppi_plus_plus", np.clip(q * cov / v, 0, 1)),
            ]:
                put(k, x, F, a)
            b, c = np.linalg.lstsq(np.column_stack([x, np.ones(n)]), y, rcond=None)[0]
            put(
                "linear_calibration",
                (b * x + c).clip(y.min(), y.max()),
                (b * F + c).clip(y.min(), y.max()),
                q,
            )
            h = iso(x, y)
            put("isotonic_calibration_min10", h(x), h(F), q)
        for k, ev in store.items():
            e, w = np.array(ev).T
            a = d.loc[(d.n_labeled == n) & (d.estimator == k)].iloc[0]
            row = dict(data=name, n=n, N=N, method=k)
            for field, obs in zip(
                ["mean_bias", "mse", "coverage", "mean_ci_width"], stat(e, w, z)
            ):
                row[field] = obs
                row[field + "_paper"] = a[field]
                row[field + "_match"] = np.isclose(obs, a[field], atol=1e-9, rtol=1e-8)
            out.append(row)
            for ref in ["ppi", "aipw", "linear_calibration", "classical"]:
                e0, w0 = np.array(store[ref]).T

                def ratio(xx, yy):
                    f = xx.mean() / yy.mean()
                    return f, ((xx - f * yy) / yy.mean()).std(ddof=1) / np.sqrt(len(xx))

                a, b = ratio(e**2, e0**2)
                c, h = ratio(w, w0)
                vs.append(
                    dict(
                        data=name,
                        n=n,
                        N=N,
                        method=k,
                        ref=ref,
                        mse_ratio=a,
                        mcse=b,
                        width_ratio=c,
                        width_mcse=h,
                    )
                )
        print(n, "ok", flush=True)
    t = pd.DataFrame(out)
    t.to_csv("match5_" + name + ".csv", index=False)
    assert t.filter(like="_match").all().all(), (
        "Published values disagree. See numerical environment notes."
    )
    print(t.groupby("method")[[k for k in t if k.endswith("match")]].sum().to_string())
    pd.DataFrame(vs).to_csv("pair5_" + name + ".csv", index=False)


if __name__ == "__main__":
    replay(names[lane()])
