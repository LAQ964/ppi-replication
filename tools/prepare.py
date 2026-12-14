"""Fetch the 3 upstream ppi_py files, or import existing original NPZs."""

import sys, subprocess, hashlib, argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from common import DATA, POOLS, MANIFEST, check

ids = {
    "forest": "1Vqi1wSmVnWh_2lLQuDwrhkGcipvoWBc0",
    "galaxies": "1pDLQesPhbH5fSZW1m4aWC-wnJWnp1rGV",
    "census_income": "15dZeWw-RTw17-MieG4y1ILTZlreJOmBS",
}


def install(name, values):
    check(name, values)
    path = POOLS / (name + ".npz")
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **values)
    path.with_suffix(".tmp").replace(path)
    print(name, len(values["y"]), "validated")


def prepare(source, download):
    if download:
        source.mkdir(exist_ok=True, parents=True)
    for name, fileid in ids.items():
        path = source / (name + ".npz")
        if not path.exists() and download:
            tmp = path.with_suffix(".part")
            subprocess.run(
                [sys.executable, "-m", "gdown", fileid, "-O", str(tmp)], check=True
            )
            if (
                hashlib.sha256(tmp.read_bytes()).hexdigest()
                != MANIFEST[name]["source_sha256"]
            ):
                raise ValueError(
                    f"{name} download differs from pinned upstream. Check the source version."
                )
            tmp.replace(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Provide {path} or run python tools/prepare.py --download"
            )
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != MANIFEST[name]["source_sha256"]
        ):
            raise ValueError(f"{name}: not the original pinned NPZ")
        with np.load(path, allow_pickle=False) as d:
            y = d["Y"].astype(float).ravel()
            install(name, dict(y=y, f=d["Yhat"].astype(float).ravel()))
        if name == "census_income":
            # Independent forest audit subset. No train/test row IDs are distributed.
            idx = np.arange(len(y))

            def holdout(x, seed):
                split = GroupShuffleSplit(1, train_size=0.5, random_state=seed)
                _, test = next(split.split(x, groups=x))
                return x[test]

            test = holdout(holdout(idx, 20261204), 20261205)
            with np.load(DATA / "predictions/census.npz", allow_pickle=False) as pred:
                install("census", dict(y=y[test], **dict(pred)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "upstream")
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    prepare(a.source, a.download)
