"""NISB folder with some training cubes, or a crop of one, as in the paper's run with the same seed."""

import argparse
import os
import random

import numpy as np
import zarr

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("source", help="NISB/train_100")
ap.add_argument("out", help="NISB/NEW_SETTING")
ap.add_argument("--cubes", type=int, default=1)
ap.add_argument(
    "--fraction",
    type=float,
    choices=[0.1, 0.01, 0.001],
    help="crop of the first cube; smaller crops lie inside larger ones",
)
ap.add_argument("--seed", type=int, default=0, help="seed of the BANIS run")
a = ap.parse_args()

source = os.path.abspath(a.source)
os.makedirs(f"{a.out}/train")
for split in ("val", "test"):
    os.symlink(f"{source}/{split}", f"{a.out}/{split}")
cubes = sorted((c for c in os.listdir(f"{source}/train") if "seed" in c), key=lambda c: f"{c}/data.zarr")
random.seed(a.seed)
random.shuffle(cubes)
if not a.fraction:
    for c in cubes[: a.cubes]:
        os.symlink(f"{source}/train/{c}", f"{a.out}/train/{c}")
else:
    cube = zarr.open(f"{source}/train/{cubes[0]}/data.zarr", mode="r")
    shape = cube["seg"].shape
    rng, lo, hi = np.random.default_rng(a.seed), [0, 0, 0], list(shape)
    for f in (0.1, 0.01, 0.001):
        if f < a.fraction:
            break
        side = round((f * np.prod(shape, dtype=float)) ** (1 / 3))
        lo = [int(rng.integers(l, h - side + 1)) for l, h in zip(lo, hi)]
        hi = [l + side for l in lo]
    box = tuple(slice(l, h) for l, h in zip(lo, hi))
    print(cubes[0], "crop", list(zip(lo, hi)))
    crop = zarr.open_group(f"{a.out}/crop/data.zarr", mode="w")
    for name in ("img", "seg"):
        x = cube[name][box]
        crop.create_array(name, shape=x.shape, dtype=x.dtype, chunks=(min(256, side),) * 3 + x.shape[3:])[:] = x
    for i in range(int(np.prod(shape) / 128**3) // max(1, side**3 // 128**3) + 1):
        os.symlink("../crop", f"{a.out}/train/seed{i}")
print(sorted(os.listdir(f"{a.out}/train"))[:5], len(os.listdir(f"{a.out}/train")))
