"""Launch independent Monte Carlo streams in a reproducible job index order."""

import os, sys, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "published": 3,
    "calibration": 10,
    "controls": 15,
    "forest": 10,
    "strata": 6,
    "selection": 5,
    "synthetic": 7,
    "weights": 1,
    "insurance": 1,
    "budget": 1,
    "overlap": 1,
    "diagnosis": 1,
    "gains": 1,
}
JOBS = [
    (group, i + (group == "forest")) for group, n in GROUPS.items() for i in range(n)
]


def one(job, work):
    name, i = job
    env = dict(
        os.environ,
        PPI_LANE=str(i),
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    if name == "published":
        env["NPY_DISABLE_CPU_FEATURES"] = (
            "AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX2"
        )
    log = work / f"{name}-{i}.log"
    with log.open("w", encoding="utf8") as f:
        result = subprocess.run(
            [
                sys.executable,
                "-u",
                str(ROOT / "experiments" / f"{name}.py"),
                "--save" if name == "gains" else "run",
            ],
            cwd=work,
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env,
        )
    if result.returncode:
        raise RuntimeError(f"{job} failed. See {log}\n" + log.read_text()[-1200:])
    print("done", name, i, flush=True)


def compute(work, workers, group=None):
    work.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in JOBS if not group or group == j[0]]
    if not jobs:
        raise ValueError(group)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda j: one(j, work), jobs))


if __name__ == "__main__":
    work = ROOT / "outputs" / "raw"
    work.mkdir(parents=True, exist_ok=True)
    one(JOBS[int(sys.argv[1])], work)
