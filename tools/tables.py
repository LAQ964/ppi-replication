"""Build companion tables from retained aggregate records. Standard library only."""

from pathlib import Path
import csv, math
import os

root = Path(__file__).resolve().parents[1]
D = Path(os.getenv("PPI_TABLES", str(root / "data/reference")))
dest = root / "outputs/tables"
dest.mkdir(exist_ok=True, parents=True)


def read(name):
    with (D / (name + ".csv")).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def get(t, **keys):
    a = [r for r in t if all(r[k] == str(v) for k, v in keys.items())]
    assert len(a) == 1, (keys, len(a))
    return a[0]


def val(r, k, d=2, f=100):
    return f"{float(r[k]) * f:.{d}f}"


def raw(r, k, d=3):
    return val(r, k, d, 1)


def write(name, rows):
    (dest / (name + ".tex")).write_text(
        "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows),
        encoding="utf8",
    )
    print(name, len(rows))


a = read("v5_reproduction")
assert len(a) == 180
for r in a:
    for k in ["mean_bias", "mse", "coverage", "mean_ci_width"]:
        assert r[k + "_match"] == "True" and abs(
            float(r[k]) - float(r[k + "_paper"])
        ) <= 1e-9 + 1e-8 * abs(float(r[k + "_paper"]))
b = read("objectives")
rows = []
for key, label in zip(
    ("power", "bike", "material", "wine", "census"),
    ("电厂", "单车", "材料", "葡萄酒", "收入"),
):
    for n in (80, 400):
        x = get(b, data=key, n=n, task="threshold", method="iso", ref="line")
        y = get(b, data=key, n=n, task="threshold", method="line", ref="line")
        u = get(b, data=key, n=n, task="mean", method="iso", ref="line")
        rows.append(
            [
                label,
                n,
                raw(u, "mse_ratio"),
                raw(x, "mse_ratio"),
                raw(x, "se_mse"),
                val(y, "coverage"),
                val(x, "coverage"),
                val(x, "cover_diff"),
                val(x, "se_diff"),
            ]
        )
write("c6", rows)
a = read("layers")
b = read("quota")
rows = []
for key, label in enumerate(["公开", "重训"]):
    group = [get(a, s=key, m=400, rule="2", layer=i) for i in range(1, 11)]
    for k, method in [("var", "label"), ("var_res", "resid")]:
        total = sum(float(r[k]) for r in group)
        assert (
            abs(
                total
                - float(get(b, pool=key, m=400, rule="2", method=method)["design_var"])
            )
            < 1e-13
        )
    for r in group:
        rows.append(
            [
                label,
                r["layer"],
                r["size"],
                r["pos"],
                r["k"],
                val(r, "p0"),
                val(r, "var", 3, 1e6),
                val(r, "var_res", 3, 1e6),
            ]
        )
    print(label, math.prod(float(r["p0"]) for r in group[:6]))
write("c7", rows)
rows = []
for B in (12000, 120000):
    t = read("control" + str(B))
    for k in (0, 20, 40, 60, 80):
        r = get(t, group=k)
        assert round(float(r["cover"]) * int(r["total"])) == int(r["total"]) - int(
            r["hi"]
        ) - int(r["lo"])
        rows.append(
            [
                f"{B:,}",
                k,
                f"{int(r['total']):,}",
                val(r, "bias", 3),
                val(r, "cover"),
                val(r, "seCov"),
                r["hi"],
                r["lo"],
            ]
        )
write("c8", rows)
t = read("decide")
rows = []
for k, label, n, N in [
    ("galaxy", "重训星系", 80, 80),
    ("pulsar", "脉冲星", 400, 6400),
    ("bank", "银行", 400, 6400),
]:
    for e in (0.0, 0.1):
        r = get(t, panel=k, n=n, N=N, eta=e)
        rows.append(
            [
                label,
                n,
                N,
                int(e * 100),
                raw(r, "d", 4),
                val(r, "coverage"),
                val(r, "positive"),
                val(r, "negative"),
                val(r, "ambiguous"),
            ]
        )
write("c9", rows)
z = read("selection")
rows = []
for task, name in zip(
    ["forest", "galaxy", "bank", "pulsar", "web-hgb"],
    ["森林", "重训星系", "银行", "脉冲星", "钓鱼网页"],
):
    for n in (80, 400):
        r = get(
            z, data=task, n_total=n, N=n * 16, eta="0.0", design="full", base="wilson"
        )
        c = float(r["rate"])
        if 0 < c < 1:
            assert (
                abs(
                    c * float(r["conditional_ppi"])
                    + (1 - c) * float(r["conditional_base"])
                    - float(r["cover"])
                )
                < 1e-10
            )
        rows.append(
            [
                name,
                n,
                val(r, "rate"),
                val(r, "ppi_cov"),
                val(r, "conditional_ppi") if c else "---",
                val(r, "cover"),
                val(r, "lottery_cov"),
                val(r, "selection_diff"),
                val(r, "se_diff"),
            ]
        )
write("c10", rows)
rows = []
with (D / "gains.csv").open(encoding="utf-8") as stream:
    for r in csv.DictReader(stream):
        p = float(r["coverage"])
        R = int(r["R"])
        assert (
            sum(int(r[k]) for k in ["invalid", "upper_below", "lower_above", "covered"])
            == R
        )
        assert abs(int(r["covered"]) / R - p) < 1e-10
        rows.append(
            [
                {"bank": "银行", "pulsar": "脉冲星"}[r["pool"]],
                f"{int(r['n']):,}",
                val(r, "truth"),
                val(r, "coverage"),
                f"{100 * math.sqrt(p * (1 - p) / R):.2f}",
                val(r, "median_length_valid"),
                r["upper_below"],
                r["lower_above"],
                r["invalid"],
            ]
        )
write("c11", rows)
