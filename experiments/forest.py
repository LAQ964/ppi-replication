from forest_math import (
    np,
    pd,
    sys,
    os,
    time,
    Y,
    F,
    M,
    mu,
    b,
    sample,
    calc,
    pred,
    summary,
    save,
    ratio,
    se,
    defaultdict,
)

test = sys.argv[1] == "test"
lane = int(os.environ.get("PPI_LANE", 0))


def run(tag, n, N, split, R, serial, scale=1.0, ind=False):
    if test:
        R = 20
    # Identical draws within each one-variable series, different streams for the two samples.
    nums = [13002, serial, int(split)]
    g, u, w = [np.random.default_rng(nums + [v]) for v in [0, 1, 2]]
    alpha = b / scale
    q = N / (n + N)
    values = defaultdict(list)
    for a in range(0, R, 50):
        z = min(50, R - a)
        if split:
            i, j = sample(g, n, N, z, True)
        elif tag == "fixed_n":
            i = g.integers(M, size=(z, n))
            j = u.integers(M, size=(z, 16 * n))[:, :N]
        elif tag == "fixed_N":
            i = g.integers(M, size=(z, 1200))[:, :n]
            j = u.integers(M, size=(z, N))
        else:
            i, j = sample(g, n, N, z, False)
        H = calc(Y[i], F[i] * scale, F[j] * scale)
        lam = {
            "label": 0.0,
            "ppi": 1.0,
            "aipw": q,
            "ideal": q * alpha,
            "ideal_clip": np.clip(q * alpha, 0, 1),
            "tuned": H["free"].clip(0, 1),
            "free": H["free"],
        }
        if ind:
            i2, j2 = sample(w, n, N, z, split)
            lam["independent"] = calc(Y[i2], F[i2], F[j2])["free"].clip(0, 1)
        for se_type in ["native", "ddof1"] + (["design"] if split else []):
            for k, l in lam.items():
                values[se_type, k].append(pred(H, l, se_type))
    rows = []
    decomp = []
    raw = {}
    for how in ["native", "ddof1"] + (["design"] if split else []):
        data = {k: np.hstack(values[how, k]) for k in lam}
        meta = dict(
            tag=tag,
            n=n,
            N=N,
            split="partition" if split else "iid",
            scale=scale,
            b=alpha,
            q=q,
            se_type=how,
        )
        rows += summary(data, ["label", "ppi", "aipw", "ideal", "tuned"], **meta)
        if how != "native":
            continue
        e = {k: A[0] ** 2 for k, A in data.items()}
        parts = {
            "pool": e["ppi"] - e["aipw"],
            "room": e["aipw"] - e["ideal"],
            "cost": e["tuned"] - e["ideal"],
            "net": e["aipw"] - e["tuned"],
            "total": e["ppi"] - e["tuned"],
        }
        if ind:
            parts.update(
                weight_variation=e["independent"] - e["ideal"],
                reuse=e["tuned"] - e["independent"],
            )
        np.testing.assert_allclose(
            parts["pool"] + parts["room"] - parts["cost"], parts["total"], atol=1.0e-13
        )
        for k, x in parts.items():
            r, s = ratio(x, e["label"])
            decomp.append(
                dict(
                    **meta,
                    R=R,
                    part=k,
                    gain=x.mean(),
                    mcse=se(x),
                    scaled=r,
                    scaled_se=s,
                    lo=x.mean() - 1.96 * se(x),
                    hi=x.mean() + 1.96 * se(x),
                )
            )
        for k, v in data.items():
            raw[k] = v

    return rows, decomp


def work(lane):
    rows = []
    dec = []
    t = time.monotonic()

    def add(*a):
        x, y = run(*a)
        rows.extend(x)
        dec.extend(y)

    if lane == 1:
        for m in [650, 750]:
            for s in [False, True]:
                add("boundary", m, M - m, s, 6000, m)
    elif lane in [2, 3]:
        m = [200, 800][lane - 2]
        for r in [0.5, 1, 1.25, 1.5, 2, 4, 16]:
            for scale in [1.0, 0.5] if r in [1, 4] else [1.0]:
                add("fixed_n", m, int(r * m), False, 6000, 3000 + m, scale)
    elif lane == 4:
        for m in [100, 200, 400, 600, 800, 1000, 1200]:
            add("fixed_N", m, 1000, False, 6000, 5000)
    else:
        m = [200, 500, 800][(lane - 5) // 2]
        s = (lane - 5) % 2 == 1
        add("confirm", m, M - m, s, 20000, 7000 + m, 1.0, True)
    print(lane, round(time.monotonic() - t, 3))
    return pd.DataFrame(rows), pd.DataFrame(dec)


if test:
    for i in range(1, 11):
        x, y = work(i)
        assert len(x) > 0 and (x.valid == 20).all() and len(y) > 0
    print("all interfaces passed")
else:
    x, y = work(lane)
    save("result" + str(lane), x)
    save("part" + str(lane), y)
