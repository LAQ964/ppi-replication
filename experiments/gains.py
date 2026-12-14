"""Direct standard deviation reduction: independent empirical-population tests."""

from pathlib import Path
import csv, sys
import numpy as np

root = Path(__file__).resolve().parents[1]
Z = 1.959963984540054


def gain(y, f):
    # Both estimands use the same paired sample. Ratio N/n is fixed at 16.
    x = y - y.mean(axis=-1, keepdims=True)
    u = f - f.mean(axis=-1, keepdims=True)
    a = (x - u) ** 2 + u**2 / 16
    b = x * x
    A = a.mean(axis=-1, keepdims=True)
    B = b.mean(axis=-1, keepdims=True)
    ok = (A > 0) & (B > 0)
    A = np.where(ok, A, 1.0)
    B = np.where(ok, B, 1.0)
    psi = (a / A - b / B) / 2
    se = psi.std(axis=-1, ddof=1) / np.sqrt(y.shape[-1])
    t = (np.log(A / B) / 2)[..., 0]
    valid = ok[..., 0] & (se > 0) & np.isfinite(se)
    return 1 - np.exp(t), 1 - np.exp(t + Z * se), 1 - np.exp(t - Z * se), valid


def run():
    rows = []
    for j, name in enumerate(("bank", "pulsar")):
        with np.load(root / "data" / "pools" / (name + ".npz")) as d:
            Y, F = d["y"].astype(float), d["f"].astype(float)
        truth = 1 - np.sqrt(((Y - F).var() + F.var() / 16) / Y.var())
        if not j:
            i = np.random.default_rng(20261214).integers(len(Y), size=400)
            print("bank single sample", gain(Y[i], F[i]), "truth", truth)
        for n in [80, 400, 1600]:
            rng = np.random.default_rng([20261214, 721, j, n])
            batch = []
            for _ in range(120):
                i = rng.integers(len(Y), size=(100, n))
                batch.append(np.column_stack(gain(Y[i], F[i])))
            point, lower, upper, ok = np.concatenate(batch).T
            ok = ok.astype(bool)
            below = ok & (upper < truth)
            above = ok & (lower > truth)
            hit = ok & (lower <= truth) & (truth <= upper)
            assert (below + above + hit == ok).all()
            row = [
                name,
                n,
                16 * n,
                len(ok),
                truth,
                int((~ok).sum()),
                int(below.sum()),
                int(above.sum()),
                int(hit.sum()),
                float(hit.mean()),
                float(np.median((upper - lower)[ok])),
            ]
            print(row)
            rows.append(row)
    return rows


if __name__ == "__main__":
    rows = run()
    fn = (
        Path("gains.csv")
        if "--save" in sys.argv
        else root / "data" / "reference" / "gains.csv"
    )
    if "--save" in sys.argv:
        with fn.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                "pool n N R truth invalid upper_below lower_above covered coverage median_length_valid".split()
            )
            w.writerows(rows)
    else:
        with fn.open(encoding="utf-8") as f:
            old = list(csv.reader(f))[1:]
        assert len(rows) == len(old)
        for a, b in zip(rows, old):
            assert a[0] == b[0]
            np.testing.assert_allclose(
                a[1:], list(map(float, b[1:])), atol=1e-10, rtol=0
            )
