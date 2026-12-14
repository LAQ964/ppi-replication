import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from common import REF

out = Path(".")
mode = sys.argv[1]
lane = int(os.environ.get("PPI_LANE", "0"))
configs = [(400, 16), (100, 16), (1600, 16), (400, 1), (400, 4), (400, 64), (400, 16)]
z = np.arange(-4, 5) / np.sqrt(20 / 3)
Z = 1.959963984540054


def mc(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def save(t, name):
    p = out / (name + ".csv")
    t.to_csv(p.with_suffix(".part"), index=False)
    p.with_suffix(".part").replace(p)


def run(task, check=False):
    n, k = configs[task]
    N = n * k
    q = k / (1 + k)
    R = 12000
    seed = 0 if task != 6 else 99900
    originalA = [i / 100 for i in range(2, 31, 2)]
    originalB = [0.0] + originalA
    gridA = sorted(set(originalA + [0.09, 0.085, 0.17, q * 0.09, 2 * q * 0.09]))
    gridB = sorted(
        set(
            originalB
            + [0.085, 0.15, 0.165, 0.17, 0.175, 0.19]
            + [v for v in [0.16 / q, 0.16 / (2 * q)] if v <= 0.30]
        )
    )
    rng = np.random.default_rng([902022 + seed, n, k])
    m = rng.multinomial(n // 2, [1 / 9] * 9, size=(2, R))
    u = rng.multinomial(N // 2, [1 / 9] * 9, size=(2, R)).sum(0)
    ml = m.sum(0)
    old = pd.read_csv(REF / "sim.csv")
    rows = []
    pairs = []
    checks = []
    for key, grid in [("scale", gridA), ("signal", gridB)]:
        if check:
            grid = originalA if key == "scale" else originalB
        prev = None
        for x in grid:
            a, s = (0.09, x) if key == "scale" else (x, 0.16)
            noise = np.random.default_rng([902023 + seed, n])
            A = noise.binomial(m, 0.5 + a * z).sum(0)
            F = s * z
            yp = A.sum(1) / n
            cov = (A @ F - yp * (ml @ F)) / (n - 1)
            vf = ((ml + u) @ (F**2) - ((ml + u) @ F) ** 2 / (n + N)) / (n + N - 1)
            assert (vf > 0).all()
            free = q * cov / vf
            oracle = q * a / s
            weights = {
                "label": 0.0,
                "raw": 1.0,
                "aipw": q,
                "free": free,
                "bounded": free.clip(0, 1),
                "oracle": oracle,
                "oracle_bounded": min(oracle, 1.0),
            }
            base = dict(
                task=task, panel=key, n=n, N=N, k=k, R=R, a=a, s=s, oracle=oracle
            )
            for rule in ["common"] if check or task != 0 else ["common", "ppi_py_023"]:
                vals = {}
                for name, l in weights.items():
                    if rule != "common" and name in ("bounded", "free"):
                        l = free * ((n - 1) / n)
                        if name == "bounded":
                            l = l.clip(0, 1)
                    l = np.broadcast_to(l, R)
                    h = l[:, None] * F
                    L = (A - ml * h).sum(1) / n
                    P = (u * h).sum(1) / N
                    dd = int(rule == "common")
                    v = ((A - 2 * A * h + ml * h * h).sum(1) / n - L**2) / (n - dd) + (
                        (u * h * h).sum(1) / N - P**2
                    ) / (N - dd)
                    assert v.min() > -1e-12 and np.isfinite(v).all()
                    e = L + P - 0.5
                    w = 2 * Z * np.sqrt(v.clip(0))
                    c = (abs(e) <= w / 2) * 1.0
                    vals[name] = (e * e, w, c)
                    if name == "free" and key == "scale" and rule == "common":
                        if prev is not None:
                            np.testing.assert_allclose(prev, [e, w], atol=1e-12)
                        prev = np.array([e, w])
                    if name in ["free", "bounded"] and rule == "common" and check:
                        assert np.array_equal(
                            l, free if name == "free" else free.clip(0, 1)
                        )
                    if check and name in ["label", "raw", "free", "oracle"]:
                        oldname = {"free": "tune", "oracle": "ideal"}.get(name, name)
                        oldrow = old.loc[
                            (old.panel == key)
                            & (old.b == a)
                            & (old.s == s)
                            & (old.method == oldname)
                        ].iloc[0]
                        for col, val in dict(
                            width=w.mean(),
                            nmse=n * (e * e).mean(),
                            ratio=w.mean() / vals["label"][1].mean(),
                            cover=c.mean(),
                            bias=e.mean(),
                        ).items():
                            np.testing.assert_allclose(
                                val, oldrow[col], atol=1e-10, rtol=1e-9
                            )
                            checks.append(
                                [
                                    key,
                                    a,
                                    s,
                                    name,
                                    col,
                                    val,
                                    oldrow[col],
                                    abs(val - oldrow[col]),
                                ]
                            )
                    if not check:
                        rows.append(
                            dict(
                                **base,
                                rule=rule,
                                method=name,
                                weight=l.mean(),
                                weight_sd=l.std(),
                                at0=(l == 0).mean(),
                                at1=(l == 1).mean(),
                                bias=e.mean(),
                                mse=(e * e).mean(),
                                mse_se=mc(e * e),
                                width=w.mean(),
                                ratio=w.mean() / vals["label"][1].mean(),
                                cov=c.mean(),
                                cov_se=mc(c),
                                below=(e < -w / 2).mean(),
                                above=(e > w / 2).mean(),
                                varcal=v.mean() / e.var(ddof=1),
                            )
                        )
                if check:
                    continue
                for method, ref in [
                    ("raw", "label"),
                    ("aipw", "label"),
                    ("bounded", "label"),
                    ("free", "label"),
                    ("free", "raw"),
                    ("bounded", "raw"),
                    ("aipw", "raw"),
                    ("free", "bounded"),
                    ("bounded", "aipw"),
                    ("free", "aipw"),
                    ("free", "oracle"),
                    ("bounded", "oracle_bounded"),
                    ("oracle_bounded", "oracle"),
                ]:
                    pp = dict(**base, rule=rule, method=method, ref=ref)
                    for t, v, r in zip(
                        ["mse", "width", "cov"], vals[method], vals[ref]
                    ):
                        pp[t + "_diff"] = (v - r).mean()
                        pp[t + "_diff_se"] = mc(v - r)
                        if t == "cov":
                            continue
                        p = v.mean() / r.mean()
                        pp[t + "_ratio"] = p
                        pp[t + "_ratio_se"] = mc(v - p * r) / r.mean()
                    pairs.append(pp)
    if check:
        assert len(checks) == 620
        c = pd.DataFrame(
            checks,
            columns=["panel", "a", "s", "method", "metric", "new", "old", "abs_diff"],
        )
        print("replay", len(c), "max absolute error", c.abs_diff.max())
        save(c, "replay")
    else:
        print(task, n, N, len(rows), len(pairs))
        save(pd.DataFrame(rows), "summary" + str(task))
        save(pd.DataFrame(pairs), "pair" + str(task))


def merge():
    for pat, expected in [("summary", 7), ("pair", 13)]:
        a = pd.concat(
            [pd.read_csv(out / (pat + str(i) + ".csv")) for i in range(7)],
            ignore_index=True,
        )
        assert (a.groupby(["task", "rule", "panel", "a", "s"]).size() == expected).all()
        assert a.notna().all().all()
        save(a, "all_" + pat)
        b = a.query(
            'task==0 and rule=="common" and panel=="signal" and a in [0,.08,.16,.17,.20,.30]'
        )
        save(b, "focus_" + pat)
    print("all checks passed")


if mode == "check":
    run(0, True)
elif mode == "merge":
    merge()
else:
    run(lane)
