"""Assemble independent trial batches, compare every column to saved aggregates."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data/reference"
RAW = ROOT / "outputs/raw"
OUT = ROOT / "outputs/recomputed"
DATASETS = ["forest", "galaxies", "census_income"]


def tables():
    def stack(prefix, keys):
        return pd.concat(
            [
                pd.read_csv(RAW / f"{prefix}{k}.csv", float_precision="round_trip")
                for k in keys
            ],
            ignore_index=True,
        )

    for name, prefix, keys in [
        ("v5_reproduction", "match5_", DATASETS),
        ("v5_pairs", "pair5_", DATASETS),
        ("forest_results", "result", range(1, 11)),
        ("forest_decomposition", "part", range(1, 11)),
        ("v5_controls", "extra5_", range(15)),
        ("objectives", "recheck", range(10)),
        ("selection", "choose", range(5)),
        ("quota", "strata", range(6)),
        ("layers", "detail", range(6)),
    ]:
        yield name, stack(prefix, keys)
    for name in (
        "CD_result",
        "control12000",
        "control120000",
        "decide",
        "gains",
        "insurance",
        "means",
    ):
        yield name, pd.read_csv(RAW / (name + ".csv"), float_precision="round_trip")
    df = stack("summary", range(7))
    df[["a", "s"]] = df[["a", "s"]].round(12)
    yield (
        "final_summary",
        df.drop_duplicates(["task", "rule", "panel", "a", "s", "method"]),
    )
    rows = []
    for panel in ("power", "bike", "material"):
        with np.load(ROOT / "data/pools" / (panel + ".npz")) as d:
            f = d["f_forest"]
            cut = d["cuts"][1]
            y = d["y"] <= cut
            for ids in np.array_split(np.argsort(f), 20):
                rows.append(
                    dict(
                        panel=panel,
                        cut=cut,
                        x=f[ids].mean(),
                        obs=y[ids].mean(),
                        pred=d["cdf"][1][ids].mean(),
                    )
                )
    yield "targets-source", pd.DataFrame(rows)


def compare(name, actual):
    expected = pd.read_csv(REF / f"{name}.csv", float_precision="round_trip")
    fields = {"means": ["panel", "K", "method"], "decide": ["panel", "n", "N", "eta"]}

    def align(d):
        if name in fields:
            d = d.sort_values(fields[name])
        return d.reset_index(drop=True)

    pd.testing.assert_frame_equal(
        align(expected),
        align(actual),
        check_dtype=False,
        check_exact=False,
        atol=1e-9,
        rtol=1e-8,
    )


def check_scales():
    catalog = pd.read_csv(REF / "catalog.csv").set_index("panel")
    budget = pd.read_csv(REF / "budget52.csv")
    for panel, pool, key in [
        ("web-hgb", "web-hgb", "f"),
        ("power_tree", "power", "f_tree"),
    ]:
        with np.load(ROOT / "data/pools" / (pool + ".npz"), allow_pickle=False) as data:
            y, f = data["y"].astype(float), data[key].astype(float)
        vy, vf, vr = y.var(), f.var(), (y - f).var()
        np.testing.assert_allclose(
            catalog.loc[panel, ["ysd", "fsd", "resid_sd"]].to_numpy(dtype=float),
            np.sqrt([vy, vf, vr]),
            rtol=1e-9,
        )
        rows = budget[budget.panel == panel]
        np.testing.assert_allclose(rows.Nstar, rows.n * vf / (vy - vr), rtol=1e-9)
    print("Scale figure: empirical variances and crossings OK")


def collect():
    check_scales()
    OUT.mkdir(exist_ok=True, parents=True)
    failures = []
    for name, df in tables():
        df.to_csv(OUT / f"{name}.csv", index=False)
        try:
            compare(name, df)
            print(f"{name}: {len(df)} rows OK")
        except AssertionError as e:
            failures.append(name)
            print(name, "MISMATCH", str(e)[:360], str(e)[-140:])
    if failures:
        raise ValueError(f"Unexpected results: {failures}")


if __name__ == "__main__":
    collect()
