from common import load, np, pd, os, centered, variance, ci_parts, interval, Z
from collections import defaultdict
import sys

test = sys.argv[1] == "test"
lane = int(os.getenv("PPI_LANE", "0"))
R = 40 if test else 12000


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def run(j):
    name = ["pulsar", "bank", "galaxy", "web-hgb", "forest"][j]
    Y, F = load(name)
    mu = Y.mean()
    rows = []
    for n in [80, 400]:
        for k in [1, 4, 16]:
            N = k * n
            g = np.random.default_rng([133091, j, n, N])
            bag = defaultdict(list)
            for i in range(0, R, 80):
                a = min(80, R - i)
                I = g.integers(len(Y), size=(a, n))
                y = Y[I]
                f = F[I]
                u = F[g.integers(len(Y), size=(a, N))]
                for nm, h, y0, f0, yt, ft in [
                    ("full", n, y, f, y, f),
                    (
                        "split",
                        n // 2,
                        y[:, n // 2 :],
                        f[:, n // 2 :],
                        y[:, : n // 2],
                        f[:, : n // 2],
                    ),
                    (
                        "half",
                        n // 2,
                        y[:, n // 2 :],
                        f[:, n // 2 :],
                        y[:, n // 2 :],
                        f[:, n // 2 :],
                    ),
                ]:
                    t = y0.mean(1)
                    r = y0 - f0
                    z = Z
                    wil = interval(
                        (t + z * z / (2 * h)) / (1 + z * z / h),
                        np.sqrt(t * (1 - t) / h + z * z / (4 * h * h))
                        / (1 + z * z / h),
                    )
                    opts = {
                        "ppi": interval(
                            r.mean(1) + u.mean(1),
                            np.sqrt(variance(r) / h + variance(u) / N),
                        ),
                        "wald": interval(t, np.sqrt(variance(y0) / h)),
                        "wilson": wil,
                    }
                    for method, ci in opts.items():
                        e, w, c = ci_parts(ci, mu)
                        bag[nm, method].append(np.stack([e, w, c]))
                    x = centered(ft)
                    b = centered(yt)
                    for eta in [0.0, 0.05, 0.1]:
                        delta = (
                            2 * x * b - (1 + h / N) * x * x - eta * (2 - eta) * b * b
                        )
                        sd = delta.std(1, ddof=1) / np.sqrt(h)
                        take = (sd > 0) & (delta.sum(1) / (h - 1) > Z * sd)
                        bag[nm, eta].append(take)
            for nm in ["full", "split", "half"]:
                p = np.hstack(bag[nm, "ppi"])
                for base in ["wilson", "wald"]:
                    d = np.hstack(bag[nm, base])
                    for eta in [0.0, 0.05, 0.1]:
                        A = np.hstack(bag[nm, eta])
                        pi = A.mean()
                        assert len(A) == R
                        # independent lottery analytically integrated over an independent random choice
                        w = np.where(A, p[1], d[1])
                        c = np.where(A, p[2], d[2])
                        mix = (1 - pi) * d[2] + pi * p[2]
                        loss = (A - pi) * ((p[2] - d[2]) - (p[2] - d[2]).mean())
                        assert np.isclose(c.mean() - mix.mean(), loss.mean())
                        rows.append(
                            dict(
                                data=name,
                                n_total=n,
                                N=N,
                                R=R,
                                design=nm,
                                n_used=n if nm == "full" else n // 2,
                                base=base,
                                eta=eta,
                                rate=pi,
                                cover=c.mean(),
                                se_cover=se(c),
                                width=w.mean(),
                                se_width=se(w),
                                ppi_cov=p[2].mean(),
                                base_cov=d[2].mean(),
                                ppi_width=p[1].mean(),
                                base_width=d[1].mean(),
                                lottery_cov=mix.mean(),
                                lottery_width=((1 - pi) * d[1] + pi * p[1]).mean(),
                                selection_diff=loss.mean(),
                                se_diff=se(loss),
                                cov_vs_base=(c - d[2]).mean(),
                                se_vs_base=se(c - d[2]),
                                conditional_ppi=p[2, A].mean() if A.any() else np.nan,
                                conditional_base=d[2, ~A].mean()
                                if not A.all()
                                else np.nan,
                            )
                        )
    print(name, len(rows))
    if not test:
        pd.DataFrame(rows).to_csv(f"choose{j}.csv", index=False)


for j in range(5) if test else [lane]:
    run(j)
