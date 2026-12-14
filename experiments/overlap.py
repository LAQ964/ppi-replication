import csv
from common import load, diagnostic, np, Z

Y, F = load("pulsar")
mu = Y.mean()
from pathlib import Path
from collections import defaultdict

n = 80
N = 1280
for R, seed in [(12000, [133091, 0, 80, 1280]), (120000, [20261214, 195, 80])]:
    g = np.random.default_rng(seed)
    g2 = np.random.default_rng([44121, 20261214, R])
    store = defaultdict(list)
    for k in range(0, R, 80):
        i = g.integers(len(Y), size=(80, n))
        y = Y[i]
        f = F[i]
        u = F[g.integers(len(Y), size=(80, N))]
        j = g2.integers(len(Y), size=(80, n))
        e = y - f

        def var(a):
            return a.var(1, ddof=1)

        def mean(a):
            return a.mean(1)

        for key, val in dict(
            err=mean(e) + mean(u) - mu,
            s=np.sqrt(var(e) / n + var(u) / N),
            u=mean(u),
            r=mean(e),
            v=var(e),
            vy=var(y),
            vf=var(f),
            p=mean(y),
            fp=((y == 0) & (f >= 0.5)).sum(1),
            fn=((y == 1) & (f < 0.5)).sum(1),
            fpwt=mean((1 - y) * f * (f >= 0.5)),
            nwt=mean((1 - y) * f),
            pwt=mean(y * (1 - f)),
        ).items():
            store[key].append(val)
        for h in (0, 20, 40, 60, 80):
            z = np.concatenate((i[:, :h], j[:, h:]), axis=1)
            ci, ok = diagnostic(Y[z], F[z], n, N)
            store[h].append((ci[:, 1] > 0) & ok)
    w = {k: np.concatenate(v) for k, v in store.items()}
    A = w[80]
    err = w["err"]
    s = w["s"]
    cc = abs(err) <= Z * s
    hi = err > Z * s
    lo = err < -Z * s
    oracle = np.sqrt((Y - F).var() / n + F.var() / N)
    print("R", R, "conditional X precision by overlap")

    def m(x):
        return x[b].mean()

    rows = []
    for k in [
        "all",
        0,
        20,
        40,
        60,
        80,
        "unselected",
        "miss",
        "hit",
        "fp0",
        "fp1",
        "fp2+",
    ]:
        if type(k) == int:
            b = w[k]
        else:
            b = {
                "all": np.ones(R, bool),
                "unselected": ~A,
                "miss": A & ~cc,
                "hit": A & cc,
                "fp0": A & (w["fp"] == 0),
                "fp1": A & (w["fp"] == 1),
                "fp2+": A & (w["fp"] >= 2),
            }[k]
        d = dict(
            group=k,
            total=b.sum(),
            rate=b.mean(),
            cover=m(cc),
            hi=(b & hi).sum(),
            lo=(b & lo).sum(),
            bias=m(err),
            sd=err[b].std(ddof=1),
            meanSE=m(s),
            hwidth=Z * m(s),
            seCov=cc[b].std(ddof=1) / np.sqrt(b.sum()),
            pred=m(w["u"]),
            corr=m(w["r"]),
            neg=m(w["nwt"]),
            pos=m(w["pwt"]),
            fpneg=m(w["fpwt"]),
            fp=m(w["fp"]),
            fn=m(w["fn"]),
            numpos=n * m(w["p"]),
            s2r=m(w["v"]),
            s2y=m(w["vy"]),
            s2f=m(w["vf"]),
            oracle=m(abs(err) <= Z * oracle),
        )
        rows.append(d)
        print(
            k,
            d["total"],
            *[
                "%.5f" % d[t]
                for t in [
                    "cover",
                    "bias",
                    "sd",
                    "meanSE",
                    "pred",
                    "corr",
                    "neg",
                    "pos",
                    "fpneg",
                    "fp",
                    "fn",
                ]
            ],
            d["hi"],
            d["lo"],
        )
    with open(Path(".") / f"control{R}.csv", "w") as f:
        x = csv.DictWriter(f, fieldnames=rows[0].keys())
        x.writeheader()
        x.writerows(rows)
    assert (A.sum(), (cc & A).sum()) == ((2135, 1700) if R == 12000 else (21083, 16465))
    print(
        "direct changes FPnegative correction",
        ((1 - Y) * F * (F >= 0.5)).mean() - w["fpwt"][A].mean(),
        "all negative",
        ((1 - Y) * F).mean() - w["nwt"][A].mean(),
        "positive",
        w["pwt"][A].mean() - (Y * (1 - F)).mean(),
    )
    print(
        "true",
        "pos",
        (Y * (1 - F)).mean(),
        "neg",
        ((1 - Y) * F).mean(),
        "half",
        Z * oracle,
    )
