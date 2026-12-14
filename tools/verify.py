"""Compare saved digits for the main and companion tables to aggregate records."""

import re, sys, json, csv
from pathlib import Path
import os

D = Path(__file__).resolve().parents[1] / "data/reference"
tables = Path(os.getenv("PPI_TABLES", str(D)))


def load(name):
    with (tables / f"{name}.csv").open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def get(rows, **keys):
    match = [r for r in rows if all(r[k] == str(v) for k, v in keys.items())]
    assert len(match) == 1, (keys, len(match))
    return match[0]


def pct(row, key):
    return 100 * float(row[key])


def from_tex(filename):
    tex = Path(filename).read_text(encoding="utf8")
    answer = []
    for i in range(1, 8):
        block = (
            tex.split(r"\tabletitle{表 5." + str(i) + "}")[1]
            .split(r"\midrule")[1]
            .split(r"\bottomrule")[0]
        )
        answer.append(
            [
                re.findall(r"\d+(?:\.\d+)?", line.replace(",", ""))
                for line in block.splitlines()
                if "&" in line
            ]
        )
    return answer


if len(sys.argv) > 1:
    paper = from_tex(sys.argv[1])

else:
    paper = json.loads((D / "paper_digits.json").read_text())


def compare(i, rows):
    check_rows(f"5.{i}", paper[i - 1], rows)


def check_rows(i, digits, rows):
    assert len(rows) == len(digits), i
    for line, (expected, actual) in enumerate(zip(digits, rows), 1):
        assert len(expected) == len(actual), (i, line, expected, actual)
        for x, y in zip(expected, actual):
            places = len(x.split(".")[1]) if "." in x else 0
            assert abs(float(x) - float(y)) <= 0.5 * 10 ** (-places) + 1e-10, (
                i,
                line,
                x,
                y,
            )
    print(f"{i}: {len(rows)} rows checked")


a = load("v5_reproduction")
rs = [
    get(a, data="galaxies", n=1000, method=t)
    for t in (
        "classical",
        "ppi",
        "aipw",
        "ppi_plus_plus",
        "linear_calibration",
        "isotonic_calibration_min10",
    )
]
compare(1, [[pct(r, k) for r in rs] for k in ("mean_ci_width", "coverage")])
a = load("forest_results")
rows = []
for n in [200, 500, 800]:
    k = dict(
        tag="confirm",
        n=n,
        N=1596 - n,
        split="iid",
        scale=1.0,
        se_type="native",
        ref="aipw",
    )
    x = get(a, method="tuned", **k)
    y = get(a, method="aipw", **k)
    rows.append(
        [
            n,
            1596 - n,
            x["mse_ratio"],
            x["mse_ratio_se"],
            x["width_ratio"],
            pct(y, "cov"),
            pct(x, "cov"),
        ]
    )
compare(2, rows)
a = load("means")
rows = []
for p in ["web-hgb", "bank", "galaxy", "bike_boost", "insurance_boost"]:
    x = [
        get(a, panel=p, n=400, N=6400, method=t)
        for t in ["label", "raw", "oracle", "tuned", "clipped"]
    ]
    rows.append(
        [x[0]["opt"]]
        + [pct(r, "n_mse") / float(x[0]["n_mse"]) for r in x[1:]]
        + [pct(r, "cover") for r in x[-2:]]
    )
compare(3, rows)
a = load("objectives")
rows = []
for d in ["power", "bike", "material", "wine", "census"]:
    u, v, w = [
        get(a, data=d, n=400, N=6400, task=t, method=m, ref="line")
        for t, m in [("mean", "iso"), ("threshold", "iso"), ("threshold", "line")]
    ]
    rows.append(
        [
            u["mse_ratio"],
            u["se_mse"],
            v["mse_ratio"],
            v["se_mse"],
            v["width_ratio"],
            pct(w, "coverage"),
            pct(v, "coverage"),
        ]
    )
compare(4, rows)
a = load("quota")
rows = []
for p, r in [(0, "prop"), (0, 2), (1, "prop"), (1, 2), (1, 20)]:
    x, y = [get(a, pool=p, m=400, rule=r, method=m) for m in ["label", "resid"]]

    def stats(z):
        return [1e4 * float(z["design_var"]), pct(z, "width"), pct(z, "coverage")]

    rows.append(
        ([] if r == "prop" else [r]) + stats(x) + [pct(x, "cover_known")] + stats(y)
    )
compare(5, rows)
a = load("selection")
rows = []
for des, base, c, w in [
    ("full", "wilson", "base_cov", "base_width"),
    ("full", "wilson", "ppi_cov", "ppi_width"),
    ("full", "wald", "cover", "width"),
    ("full", "wilson", "cover", "width"),
    ("full", "wilson", "lottery_cov", "lottery_width"),
    ("split", "wilson", "cover", "width"),
]:
    row = []
    for n in [80, 400]:
        x = get(a, data="pulsar", n_total=n, N=16 * n, eta=0.0, design=des, base=base)
        row.extend([pct(x, c), pct(x, w)])
    rows.append(row)
compare(6, rows)
a = load("control120000")
rows = []
for k in range(0, 81, 20):
    r = get(a, group=k)
    rows.append(
        [k, r["total"]] + [pct(r, t) for t in ["bias", "sd", "meanSE", "cover"]]
    )
compare(7, rows)


# Appendix tables C.1–C.5 are typeset inline. Compare with the precision
# printed in the manuscript, including signs and half-unit rounding ties.
extra = json.loads((D / "companion_digits.json").read_text(encoding="utf8"))
a = load("CD_result")
rows = []
for panel in ("web-hgb", "power_tree"):
    for N in (400, 800):
        methods = [
            get(a, panel=panel, N=N, method=m, ref="label")
            for m in ("raw", "aipw", "bounded")
        ]
        rows.append(
            [N] + [pct(r, k) for k in ("width_ratio", "cover") for r in methods]
        )
check_rows("C.1", extra["C.1"], rows)

a = load("forest_decomposition")
rows = []
for part, sign in (("pool", -1), ("room", -1), ("weight_variation", 1), ("reuse", 1)):
    r = get(
        a,
        tag="confirm",
        n=200,
        N=1396,
        split="iid",
        scale=1.0,
        se_type="native",
        part=part,
    )
    rows.append([sign * pct(r, "scaled"), pct(r, "scaled_se")])
check_rows("C.2", extra["C.2"], rows)

a = load("objectives")
b = load("v5_controls")
small, controls = [], []
for data in ("power", "bike", "material", "wine", "census"):
    x, y, z = [
        get(a, data=data, task=t, n=n, method="iso", ref="line")
        for t, n in (("threshold", 80), ("mean", 400), ("threshold", 400))
    ]
    small.append([x["mse_ratio"]] + [pct(r, "coverage") for r in (x, y, z)])
    mean = get(b, data=data, cutid=-1, method="mean_iso", n=400, ref="mean_line")
    event = [
        get(b, data=data, cutid=1, method=m, n=400, ref="mean_line")
        for m in ("step", "clipped", "mean_iso", "cdf_fixed")
    ]
    controls.append(
        [r["ratio_mse"] for r in [mean] + event]
        + [pct(r, "coverage") for r in (mean, event[2])]
    )
check_rows("C.3", extra["C.3"], small)
check_rows("C.4", extra["C.4"], controls)

a = load("quota")
rows = []
for pool in (0, 1):
    for rule in ("prop", 2, 5, 10, 20, "merge6"):
        row = [rule] if isinstance(rule, int) else []
        for method in ("label", "resid"):
            r = get(a, m=400, pool=pool, rule=rule, method=method)
            row.extend([pct(r, "width"), pct(r, "coverage")])
        rows.append(row)
check_rows("C.5", extra["C.5"], rows)

# The one-draw estimates and endpoints are independently tested in examples.py.
a = load("decide")
rows = []
for eta in (0.0, 0.1):
    r = get(a, panel="bank", n=400, N=6400, eta=eta)
    rows.append([100 * eta, r["d"], pct(r, "ambiguous")])
check_rows(
    "6.1 (population and frequency)", [[r[0], *r[-2:]] for r in extra["6.1"]], rows
)
