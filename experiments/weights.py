"""Table 5.3. Preserve paired random streams for the web and bike comparisons."""

from common import arrays, rng, np, pd, se, variance, centered, ratio, Z, R
from collections import defaultdict


def stats(t, v, ref, mu, n, fb):
    assert np.isfinite(t + v).all() and v.min() > -1.0e-9
    tr, vr = ref[:2]
    e = t - mu
    er = tr - mu
    w = 2 * Z * np.sqrt(v.clip(0))
    wr = 2 * Z * np.sqrt(vr.clip(0))
    c = (abs(e) <= w / 2).astype(float)
    cr = (abs(er) <= wr / 2).astype(float)
    d = n * (er**2 - e**2)
    a, b = ratio(w, wr)
    vv = (e - e.mean()) ** 2
    rr = (er - er.mean()) ** 2
    rv, sv = ratio(vv, rr)
    return dict(
        n_mse=n * np.mean(e**2),
        n_mse_se=se(n * e**2),
        bias=e.mean(),
        n_var=n * e.var(ddof=1),
        var_ratio=rv,
        var_ratio_se=sv,
        gain=d.mean(),
        gain_se=se(d),
        cover=c.mean(),
        cover_se=se(c),
        delta_c=(c - cr).mean(),
        delta_c_se=se(c - cr),
        low=(e > w / 2).mean(),
        high=(e < -w / 2).mean(),
        width=w.mean(),
        ratio=a,
        ratio_se=b,
        p99=np.quantile(w, 0.99),
        zero=(w == 0).mean(),
        fallback=np.mean(fb),
    )


def packed(agg):
    return {k: np.vstack(v).T for k, v in agg.items()}


out = []
n = 400
for p, source, field, lane_id in [
    ("web-hgb", "web-hgb", "f", 0),
    ("bank", "bank", "f", None),
    ("galaxy", "galaxy", "f", None),
    ("bike_boost", "bike", "f_boost", 10),
    ("insurance_boost", "insurance", "f_boost", None),
]:
    z = arrays(source)
    Y, F = z["y"].astype(float), z[field].astype(float)
    for K in [1, 2, 4, 8, 16] if lane_id is not None else [16]:
        N = K * n
        q = K / (K + 1)
        B = 100
        gen = rng("screen", lane_id if lane_id is not None else p, K)
        C = ((Y - Y.mean()) * (F - F.mean())).mean()
        V = F.var()
        opt = q * C / V
        agg = defaultdict(list)
        for rep in range(R // B):
            i = gen.integers(len(Y), size=(B, n))
            j = gen.integers(len(Y), size=(B, N))
            y = Y[i]
            f = F[i]
            u = F[j]
            d = u.mean(1) - f.mean(1)
            vy = variance(y)
            vf = variance(f)
            vu = variance(u)
            cv = (centered(y) * centered(f)).sum(1) / (n - 1)
            pooled = ((n - 1) * vf + (N - 1) * vu + n * q * d**2) / (n + N - 1)
            w = q * np.divide(cv, pooled, where=pooled > 1e-8, out=np.zeros(B))
            agg["label"].append(np.column_stack([y.mean(1), vy / n, np.zeros(B)]))
            for name, b in [
                ("raw", 1.0),
                ("oracle", opt),
                ("tuned", w),
                ("clipped", w.clip(0, 1)),
            ]:
                b = np.broadcast_to(b, (B,))
                # same variance rule for all fixed and estimated corrections
                agg[name].append(
                    np.column_stack(
                        [
                            y.mean(1) + b * d,
                            (vy - 2 * b * cv + b * b * vf) / n + b * b * vu / N,
                            b,
                        ]
                    )
                )
            agg["pooled"].append(pooled[:, None])
        data = packed(agg)

        def record(method, a, t, v, wt, fb, ideal):
            row = stats(t, v, data["label"], Y.mean(), n, fb)
            dr = n * ((data["raw"][0] - Y.mean()) ** 2 - (t - Y.mean()) ** 2)
            cost = n * ((t - Y.mean()) ** 2 - (data["oracle"][0] - Y.mean()) ** 2)
            out.append(
                dict(
                    panel=p,
                    n=n,
                    N=N,
                    R=R,
                    K=K,
                    scale=a,
                    method=method,
                    theory=ideal,
                    opt=opt / a,
                    weight=wt.mean(),
                    cliprate=np.mean((data["tuned"][2] < 0) | (data["tuned"][2] > a)),
                    vsraw=dr.mean() if a == 1 else np.nan,
                    vsraw_se=se(dr) if a == 1 else np.nan,
                    cost=cost.mean(),
                    cost_se=se(cost),
                    **row,
                )
            )

        for key in ["label", "raw", "oracle", "tuned", "clipped"]:
            t, v, w = data[key]
            b = {"label": 0, "raw": 1, "clipped": np.clip(opt, 0, 1)}.get(key, opt)
            record(
                key,
                1,
                t,
                v,
                w,
                (data["pooled"][0] <= 1e-8) & (key in ["tuned", "clipped"]),
                ((Y - b * F).var() + b * b * V / K) / Y.var(),
            )

pd.DataFrame(out).to_csv("means.csv", index=False)
