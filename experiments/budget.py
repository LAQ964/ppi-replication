"""Sixteen unlabelled budgets, with the exact original paired RNG stream."""

from common import (
    arrays,
    load,
    variance,
    centered,
    ratio,
    Z,
    REF,
    np,
    pd,
    R,
    rng,
    MANIFEST,
    Path,
    se,
)
from collections import defaultdict

out = Path(".")
z = arrays("power")
n = 400
ref = pd.read_csv(REF / "budget52.csv")
rows = []
checks = []
for key, (Y, F) in [
    ("web-hgb", load("web-hgb")),
    ("power_tree", (z["y"].astype(float), z["f_tree"].astype(float))),
]:
    sha = MANIFEST["power" if key == "power_tree" else key]["source_sha256"]
    gen = rng("boundary52", key)
    for N in [
        360,
        380,
        400,
        405,
        410,
        415,
        420,
        425,
        430,
        440,
        460,
        480,
        500,
        550,
        600,
        800,
    ]:
        row = ref[(ref.panel == key) & (ref.N == N)].iloc[0]
        assert row.sha == sha
        agg = defaultdict(list)
        q = N / (n + N)
        for _ in range(60):
            i = gen.integers(len(Y), size=(100, n))
            j = gen.integers(len(Y), size=(100, N))
            y, f, u = Y[i], F[i], F[j]
            t = y.mean(1)
            d = u.mean(1) - f.mean(1)
            vf = variance(f)
            vu = variance(u)
            v = ((n - 1) * vf + (N - 1) * vu + n * q * d * d) / (n + N - 1)
            assert (v > 0).all()
            l = q * (centered(y) * centered(f)).sum(1) / (n - 1) / v
            for method, w in [
                ("label", 0.0),
                ("raw", 1.0),
                ("aipw", q),
                ("free", l),
                ("bounded", l.clip(0, 1)),
            ]:
                w = np.broadcast_to(w, 100)
                e = (y - w[:, None] * f).mean(1) + w * u.mean(1) - Y.mean()
                s = np.sqrt(variance(y - w[:, None] * f) / n + w * w * vu / N)
                agg[method].append(np.array([e, 2 * Z * s, (abs(e) <= Z * s) * 1.0, w]))
        vals = {k: np.hstack(x) for k, x in agg.items()}
        e, w, c, _ = vals["raw"]
        for col, val in dict(
            width=w.mean(),
            cover=c.mean(),
            ratio=w.mean() / vals["label"][1].mean(),
            n_mse=n * np.mean(e**2),
            label_cover=vals["label"][2].mean(),
            label_width=vals["label"][1].mean(),
        ).items():
            np.testing.assert_allclose(val, row[col], atol=1e-10, rtol=1e-9)
            checks.append(dict(panel=key, N=N, col=col, abs_error=abs(val - row[col])))
        for name, (e, w, c, l) in vals.items():
            for base in ["label", "raw", "aipw", "bounded"]:
                er, wr, cr, _ = vals[base]
                p, ps = ratio(e**2, er**2)
                h, hs = ratio(w, wr)
                rows.append(
                    dict(
                        panel=key,
                        n=n,
                        N=N,
                        R=R,
                        method=name,
                        ref=base,
                        bias=e.mean(),
                        mse=np.mean(e**2),
                        width=w.mean(),
                        cover=c.mean(),
                        cover_se=se(c),
                        weight=l.mean(),
                        at1=(l == 1).mean(),
                        mse_ratio=p,
                        mse_se=ps,
                        width_ratio=h,
                        width_se=hs,
                        cover_diff=(c - cr).mean(),
                        diff_se=se(c - cr),
                    )
                )
d = pd.DataFrame(rows)
assert len(d) == 640 and len(checks) == 192
d.to_csv(out / "CD_result.csv", index=False)
pd.DataFrame(checks).to_csv(out / "CD_verify.csv", index=False)
print(
    d.query("N in [400,800] and ref=='label'")[
        ["panel", "N", "method", "mse_ratio", "width_ratio", "cover"]
    ]
    .round(5)
    .to_string(index=False)
)
print(
    d.query("N in [400,800] and ref=='aipw' and method=='bounded'")[
        ["panel", "N", "mse_ratio", "mse_se", "width_ratio", "cover_diff"]
    ]
    .round(6)
    .to_string(index=False)
)
print("192 checks passed")
