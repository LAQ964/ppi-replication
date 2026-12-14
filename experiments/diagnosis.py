from common import np, pd, MANIFEST, load, rng, centered, variance, interval, diagnostic

R = 6000
rows = []
diagnostics = []
for panel in ["bank", "pulsar", "galaxy"]:
    Y, F = load(panel)
    sha = MANIFEST[panel]["source_sha256"]
    for n, N in [(80, 80), (80, 1280), (400, 400), (400, 6400)]:
        gen = rng("choose", panel.split("-")[0], n, N)
        res = {}
        for b in range(R // 100):
            il = gen.integers(len(F), size=(100, n))
            iu = gen.integers(len(F), size=(100, N))
            y, f, u = Y[il], F[il], F[iu]
            vals = {"diag_full": diagnostic(y, f, n, N)[0]}
            for eta in (0, 0.1):
                cy, cf = centered(y), centered(f)
                d = 2 * cy * cf - (1 + n / N) * cf**2 - (2 * eta - eta**2) * cy**2
                vals["eta" + str(eta)] = interval(
                    d.sum(1) / (n - 1), np.sqrt(variance(d) / n)
                )
            np.testing.assert_allclose(vals["eta0"], vals["diag_full"], atol=1e-11)
            for k, v in vals.items():
                if "shortest" not in k:
                    res.setdefault(k, []).append(v)
        res = {k: np.concatenate(v) for k, v in res.items()}
        meta = dict(panel=panel, sha=sha, n=n, N=N, R=R)
        for eta in (0, 0.1):
            d = (1 - eta) ** 2 * Y.var() - (Y - F).var() - n / N * F.var()
            est, l, h = res["eta" + str(eta)].T
            valid = h > l
            diagnostics.append(
                dict(
                    **meta,
                    eta=eta,
                    d=d,
                    estimate=est.mean(),
                    bias=est.mean() - d,
                    coverage=np.mean((l <= d) & (d <= h) & valid),
                    positive=np.mean((l > 0) & valid),
                    negative=np.mean((h < 0) & valid),
                    invalid=np.mean(~valid),
                    ambiguous=np.mean((l <= 0) & (h >= 0) & valid),
                )
            )

pd.DataFrame(diagnostics).to_csv("decide.csv", index=False)
