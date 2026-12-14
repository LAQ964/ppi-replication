from common import arrays, variance, centered, rng, np, pd, se

d = arrays("insurance")
Y = d["y"].astype(float)
F = d["f_boost"].astype(float)
gen = rng("ins-exploratory-dec")
n = 400
N = 6400
q = 16 / 17
star = q * ((Y - Y.mean()) * centered(F[None, :])).mean() / F.var()
r = []
for _ in range(300):
    i = gen.integers(len(Y), size=(100, n))
    y = Y[i]
    f = F[i]
    u = F[gen.integers(len(Y), size=(100, N))]
    p = variance(np.hstack([f, u]))
    w = q * (centered(f) * centered(y)).sum(1) / (n - 1) / p
    assert p.min() > 1.0e-8
    delta = u.mean(1) - f.mean(1)
    a = y.mean(1) - Y.mean() + star * delta
    b = (w - star) * delta
    c = y.mean(1) - Y.mean() + w.clip(0, 1) * delta
    h = y.mean(1) - Y.mean() + delta

    r.append(np.array([w, delta, a, b, c, h, y.mean(1) - Y.mean()]).T)
w, delta, a, b, c, h, l = np.vstack(r).T
out = []
for group, ids in [
    ("all", np.ones(len(w), bool)),
    ("outside", (w < 0) | (w > 1)),
    ("inside", (w >= 0) & (w <= 1)),
    ("above3", w > 3),
]:
    pp = lambda d: (d * ids).mean()
    diff = n * (c * c - (a + b) ** 2)
    row = dict(
        group=group,
        count=ids.sum(),
        fraction=ids.mean(),
        raw=pp(n * h * h),
        label=pp(n * l * l),
        fixed=pp(n * a * a),
        fit=pp(n * (a + b) ** 2),
        clip=pp(n * c * c),
        cost=pp(n * b * b),
        cross=pp(2 * n * a * b),
        clip_minus_fit=pp(diff),
        se=se(diff * ids),
        vslabel=pp(n * ((a + b) ** 2 - l * l)),
        vslabel_se=se(n * ((a + b) ** 2 - l * l) * ids),
    )
    out.append(row)
print(pd.DataFrame(out).round(6).to_string(index=False))
pd.DataFrame(out).to_csv("insurance.csv", index=False)
