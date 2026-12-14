"""Generate manuscript TikZ figures. The displayed series have separate reference files."""

from pathlib import Path
import csv, math, os

root = Path(__file__).resolve().parents[1]
ref = root / "data/reference"
tables = Path(os.getenv("PPI_TABLES", str(ref)))
dest = root / "outputs"
(dest / "figures").mkdir(parents=True, exist_ok=True)


def put(k, x):
    (dest / (k + ".tex")).write_text(x.strip() + "\n", encoding="utf8")


def rows(f):
    with f.open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def num(n):
    return ("%.3f" % n).rstrip("0").rstrip(".")


def pt(x, y):
    return "(" + num(x) + "," + num(y) + ")"


def emit(s):
    out.append(s)


def line(x, y, X, Y, fmt=""):
    emit(r"\draw[" + fmt + "] " + pt(x, y) + " -- " + pt(X, Y) + ";")


def node(x, y, t, fmt=""):
    emit(r"\node[" + fmt + "] at " + pt(x, y) + " {" + t + "};")


def series(v, fmt):
    emit(
        r"\draw["
        + fmt
        + "] plot coordinates {\n  "
        + " ".join(pt(x, y) for x, y in v)
        + "\n};"
    )


def start():
    out.clear()
    emit(r"\begin{tikzpicture}[study]")


def end(name):
    emit(r"\end{tikzpicture}")
    put("figures/" + name, "\n".join(out))


def key(x, y, t, l="", m=""):
    if l:
        line(x, y, x + 21, y, l)
    if m:
        series([(x + 10.5, y)], m)
    node(x + 26, y, t, "anchor=west")


def fmt(x):
    return str(int(round(x))) if abs(round(x) - x) < 1e-6 else num(x)


def axes(
    x,
    y,
    w,
    h,
    xlim,
    ylim,
    xt,
    yt,
    xname="",
    yname="",
    headline="",
    ref=None,
    form=fmt,
    vertical=None,
):
    X = lambda k: x + (k - xlim[0]) * w / (xlim[1] - xlim[0])
    Y = lambda k: y + (k - ylim[0]) * h / (ylim[1] - ylim[0])
    line(x, y, x + w, y)
    line(x, y, x, y + h)
    if ref != None:
        line(x, Y(ref), x + w, Y(ref), "rulebase")
    if vertical != None:
        line(X(vertical), y, X(vertical), y + h, "bound")
    for v in xt:
        line(X(v), y, X(v), y - 2.6)
        node(X(v), y - 5.5, form(v), "anchor=north")
    for v in yt:
        line(x, Y(v), x - 2.7, Y(v))
        node(x - 5.3, Y(v), fmt(v), "anchor=east")
    if xname:
        node(x + w / 2, y - 25, xname)
    if yname:
        node(x - 31, y + h / 2, yname, "rotate=90")
    if headline:
        node(x + w / 2, y + h + 12, headline)
    return X, Y


def plot(pairs, style):
    assert all(-1 <= x < 460 for x, y in pairs)
    series(pairs, style)


out = []
d = rows(tables / "CD_result.csv")
start()
for i, (tag, name) in enumerate(
    [
        ("web-hgb", "(a) 钓鱼网页占比（提升树）"),
        ("power_tree", "(b) 电厂平均输出（回归树）"),
    ]
):
    x = 40 + 218 * i
    X, Y = axes(
        x,
        0,
        190,
        107,
        (344, 816),
        (60, 110),
        [400, 500, 600, 700, 800],
        [60, 70, 80, 90, 100, 110],
        r"额外评分量 $N$",
        r"相对全宽（\%）" if i == 0 else "",
        name,
        100,
    )
    for m, curve, marker in [
        ("raw", "rawcurve", "rawpoint"),
        ("aipw", "altcurve", "dotpoint"),
        ("bounded", "", "sqpoint"),
    ]:
        a = sorted(
            (int(r["N"]), 100 * float(r["width_ratio"]))
            for r in d
            if r["panel"] == tag and r["ref"] == "label" and r["method"] == m
        )
        assert len(a) == 16 and all(60 <= v <= 110 for k, v in a)
        vs = [(X(k), Y(v)) for k, v in a]
        if curve:
            plot(vs, curve)
        # Thin symbols near the crossing while retaining all values on the curves.
        plot([p for p, (k, _) in zip(vs, a) if k % 20 == 0 or k == 550], marker)
key(46, -46, "原始 PPI", "rawcurve", "rawpoint")
key(146, -46, "合并评分", "altcurve", "dotpoint")
key(247, -46, "受限调权", "", "sqpoint")
key(351, -46, "仅标签法", "rulebase")
end("budget")

# C.1. The upper pairs reproduce the original simulation, the lower pairs the zoomed empirical curves.
S = rows(ref / "sim.csv")
W = rows(ref / "budget52.csv")
P = rows(ref / "catalog.csv")
start()
for i, (panel, head, lab) in enumerate(
    [
        ("scale", r"(a) 固定真实风险差异 $a=0.09$", r"评分标准差 $s$"),
        ("signal", r"(b) 固定评分尺度 $s=0.16$", r"真实风险标准差 $a$"),
        ("web-hgb", "(c) 钓鱼网页占比", r"额外评分量 $N$"),
        ("power_tree", "(d) 电厂平均输出", r"额外评分量 $N$"),
    ]
):
    left = i % 2 == 0
    x = 40 + (i % 2) * 218
    y = 238 if i < 2 else 0
    if i < 2:
        lim = (-0.005, 0.31)
        xt = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
        form = lambda x: ("%.2f" % x if x else "0")
        v = 2 * 16 / 17 * 0.09 if i == 0 else 0.16 * 17 / 32
        keyname = "s" if i == 0 else "b"
        data = S
        methods = ["raw", "tune"]
        ylim = (97, 110) if i == 0 else (78, 110)
        yt = [98, 100, 105, 110] if i == 0 else [80, 90, 100, 110]
    else:
        lim = (354, 486)
        xt = [360, 380, 400, 420, 440, 460, 480]
        form = fmt
        data = [r for r in W if int(r["N"]) <= 480 and r["panel"] == panel]
        methods = ["raw"]
        keyname = "N"
        v = float(data[0]["Nstar"])
        ylim = (92, 108)
        yt = [92, 96, 100, 104, 108]
        cat = next(r for r in P if r["panel"] == panel)
    X, Y = axes(
        x,
        y + 72,
        190,
        102,
        lim,
        ylim,
        [],
        yt,
        "",
        r"相对全宽（\%）" if left else "",
        head,
        100,
        vertical=v,
    )
    U, V = axes(
        x,
        y,
        190,
        55,
        lim,
        (92.6, 97.4),
        xt,
        [93, 95, 97],
        lab,
        r"覆盖率（\%）" if left else "",
        ref=95,
        form=form,
        vertical=v,
    )
    node(
        X(v) + 4,
        y + 163,
        ("分界 %.3f" % v if i < 2 else "分界 %.1f" % v),
        "anchor=west",
    )
    for j, m in enumerate(methods):
        r = sorted(
            [a for a in data if a["panel"] == panel and a.get("method", "raw") == m],
            key=lambda a: float(a[keyname]),
        )
        assert len(r) >= 8
        if i < 2:
            t = [(float(a[keyname]), 100 * float(a["theory"])) for a in r]
        else:
            f, g, h = [float(cat[k]) for k in ("resid_sd", "fsd", "ysd")]
            t = [
                (k, 100 * math.sqrt(f * f + 400 / k * g * g) / h)
                for k in range(360, 481, 2)
            ]
        assert all(ylim[0] <= h <= ylim[1] for k, h in t)
        plot([(X(k), Y(h)) for k, h in t], ["rawcurve", "altcurve"][j])
        plot(
            [(X(float(a[keyname])), Y(100 * float(a["ratio"]))) for a in r],
            ["smpoints", "openpoints"][j],
        )
        points = []
        for a in r:
            pos = U(float(a[keyname])) + ((-2.05 if j == 0 else 2.05) if i < 2 else 0)
            q = float(a["cover"]) * 100
            e = 1.96 * float(a["cover_se"]) * 100
            assert q - e >= 92.6 and q + e <= 97.4
            low, high = V(q - e), V(q + e)
            line(pos, low, pos, high, "line width=.38pt")
            for Ycap in [low, high]:
                line(pos - 1.33, Ycap, pos + 1.33, Ycap, "line width=.38pt")
            points.append((pos, V(q)))
        plot(points, ["smpoints", "openpoints"][j])
key(17, -49, "原始 PPI", "rawcurve", "smpoints")
key(115, -49, "无约束调权", "altcurve", "openpoints")
key(228, -49, "理论分界", "bound")
key(331, -49, "水平参照线", "rulebase")
end("scales")

targets = rows(tables / "targets-source.csv")
start()
for i, (tag, name, axis, lim, xt) in enumerate(
    [
        (
            "power",
            r"(a) 电厂，$Y\le 451.84$",
            "预测输出（MW）",
            (426, 490),
            [430, 450, 470, 490],
        ),
        (
            "bike",
            r"(b) 单车，$Y\le 110$",
            "预测用车量（次）",
            (-12, 514),
            [0, 150, 300, 450],
        ),
        (
            "material",
            r"(c) 材料，$Y\le 20$",
            "预测临界温度（K）",
            (-3, 110),
            [0, 25, 50, 75, 100],
        ),
    ]
):
    X, Y = axes(
        39 + 146 * i,
        0,
        118,
        113,
        lim,
        (-0.045, 1.045),
        xt,
        [0, 0.5, 1],
        axis,
        "组内比例" if i == 0 else "",
        name,
    )
    for j, k in enumerate(["obs", "pred"]):
        data = [
            (X(float(a["x"])), Y(float(a[k]))) for a in targets if a["panel"] == tag
        ]
        assert len(data) == 20
        plot(data, ["rawcurve", "altcurve"][j])
        plot(data, ["smpoints", "openpoints"][j])
key(85, -50, "实测事件比例", "rawcurve", "smpoints")
key(247, -50, "森林预测的事件比例", "altcurve", "openpoints")
end("targets")
