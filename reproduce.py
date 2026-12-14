"""Offline table checks, paired simulations and full Monte Carlo replay."""

import argparse, os, subprocess, sys
from pathlib import Path
from tools.compute import GROUPS, compute

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
REF = ROOT / "data/reference"


def run(script, *args, tables=REF, cwd=ROOT):
    env = dict(
        os.environ,
        PPI_TABLES=str(tables),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    subprocess.run(
        [sys.executable, str(ROOT / script), *args], cwd=cwd, check=True, env=env
    )


def check(tables=REF):
    for name in ("verify", "tables", "figures"):
        run(f"tools/{name}.py", tables=tables)
    for ref in sorted((ROOT / "data/expected").glob("*/*.tex")):
        actual = OUT / ref.parent.name / ref.name
        if (
            actual.read_text(encoding="utf8").strip()
            != ref.read_text(encoding="utf8").strip()
        ):
            raise ValueError(f"Manuscript TeX mismatch: {actual}")
        print("OK", actual.relative_to(ROOT))


def preflight():
    sys.path.insert(0, str(ROOT / "experiments"))
    from common import arrays, MANIFEST, POOLS

    missing = [p for p in MANIFEST if not (POOLS / (p + ".npz")).is_file()]
    if missing:
        raise SystemExit(
            "Missing pools: "
            + ", ".join(missing)
            + ". Run python tools/prepare.py --download or --source DIR first."
        )
    for name in MANIFEST:
        arrays(name)


def main():
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        raise SystemExit("Run with assertions enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=["check", "examples", "experiment", "full", "collect", "validate"],
    )
    p.add_argument("--group", choices=list(GROUPS))
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if a.jobs < 1 or ((a.mode == "experiment") != (a.group is not None)):
        p.error("Only experiment takes --group (required). Use --jobs >= 1.")
    if a.mode == "check":
        check()
    elif a.mode == "validate":
        preflight()
    elif a.mode == "examples":
        run("experiments/examples.py", "--full")
        run("experiments/gains.py")
    elif a.mode == "experiment":
        compute(OUT / "raw", a.jobs, a.group)
    else:
        if a.mode == "full":
            preflight()
            compute(OUT / "raw", a.jobs)
        if not (OUT / "raw").is_dir():
            raise SystemExit("Missing outputs/raw. Run python reproduce.py full first.")
        run("experiments/synthetic.py", "check", cwd=OUT / "raw")
        run("tools/collect.py")
        check(OUT / "recomputed")
        run("experiments/examples.py")
    print("PASS", a.mode)


if __name__ == "__main__":
    main()
