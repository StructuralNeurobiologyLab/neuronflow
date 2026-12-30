"""Voxel Dice and detection of vesicle clouds on the j0126 ground-truth cubes. NF_J0126_GT: ground-truth files."""

import argparse
import json
import os

import cc3d
import h5py
import numpy as np
from scipy import ndimage

from organelle.predict import CUBES

CLASSES = ("mito", "er", "golgi", "vesicles", "clefts")
MIN_GT_VOXELS = 1000
RES = (20.0, 10.0, 10.0)
METRICS = ("mito Dice", "er Dice", "golgi Dice", "clefts Dice", "vesicles Dice", "vesicle cloud F1")
# The paper's run also resampled unreported metrics after these. Skipping their random numbers gives its intervals.
N_SKIPPED = {"mito Dice": 2, "clefts Dice": 1}


def ground_truth(files):
    masks = {}
    for kind, path in files.items():
        with h5py.File(os.path.join(os.environ["NF_J0126_GT"], path), "r") as f:
            if kind == "cellorganelles":
                labels = f["labels"][:].transpose(2, 0, 1)
                masks.update(mito=labels == 1, vesicles=labels == 2, clefts=labels == 3)
            else:
                masks[kind] = f["label"][:].squeeze().transpose(0, 2, 1) > 0
    return masks


def dice(pred, true):
    return float(2 * (pred & true).sum() / (pred.sum() + true.sum()))


def vesicle_peaks(p):
    z, y, x = np.mgrid[-1:2, -3:4, -3:4]
    ball = (z * RES[0]) ** 2 + (y * RES[1]) ** 2 + (x * RES[2]) ** 2 <= 900
    peaks, n = ndimage.label((p == ndimage.maximum_filter(p, footprint=ball)) & (p > 0.5), np.ones((3, 3, 3)))
    return np.array(ndimage.center_of_mass(peaks > 0, peaks, np.arange(1, n + 1))).reshape(-1, 3)


def cloud_detection(p, clouds):
    objects = cc3d.connected_components(clouds.astype(np.uint8), connectivity=26)
    objects = cc3d.dust(objects, threshold=50, connectivity=26)
    peaks = np.round(vesicle_peaks(p)).astype(int)
    hit = objects[tuple(peaks.T)]
    precision = float((hit > 0).mean()) if len(peaks) else 0.0
    recall = len(np.unique(hit[hit > 0])) / max(len(np.unique(objects[objects > 0])), 1)
    return 2 * precision * recall / max(precision + recall, 1e-9)


def bootstrap(x, rng):
    means = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return [float(x.mean()), *np.percentile(means, [2.5, 97.5]).tolist()]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pred", help="folder of the predictions (predict.py)")
    p.add_argument("out")
    p.add_argument("names", nargs=2, metavar="NAME")
    args = p.parse_args()
    scores = {}
    for name, cube in CUBES.items():
        if not all(
            os.path.exists(os.path.join(os.environ["NF_J0126_GT"], path)) for path in cube["ground_truth"].values()
        ):
            print(f"{name}: no ground truth, skipped")
            continue
        pred = [np.load(f"{args.pred}/{name}_{n}.npy") for n in args.names]
        for c, mask in ground_truth(cube["ground_truth"]).items():
            if mask.sum() < MIN_GT_VOXELS:
                continue
            k = CLASSES.index(c)
            scores.setdefault(f"{c} Dice", {})[name] = [dice(q[k] > 127, mask) for q in pred]
            if c == "vesicles":
                f1 = [cloud_detection(q[k].astype(np.float32) / 255, mask) for q in pred]
                scores.setdefault("vesicle cloud F1", {})[name] = f1
    summary, rng = {}, np.random.default_rng(0)
    for metric in [m for m in METRICS if m in scores]:
        a, b = np.array(list(scores[metric].values())).T
        rows = {args.names[0]: a, args.names[1]: b, "difference": a - b}
        summary[metric] = {"cubes": len(a), **{k: bootstrap(x, rng) for k, x in rows.items()}}
        rng.integers(0, len(a), (3 * N_SKIPPED.get(metric, 0), 10000, len(a)))
        print(metric, {k: v if k == "cubes" else np.round(v, 3).tolist() for k, v in summary[metric].items()})
    json.dump({"summary": summary, "per_cube": scores}, open(args.out, "w"), indent=1)
