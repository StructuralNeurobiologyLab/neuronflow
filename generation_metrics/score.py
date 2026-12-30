"""Image MMD, segmentation MMD and MMD_geo of all volumes in a folder written by volumes.py: means over the real sets.
The floor of a real set is its mean distance to the other real sets."""

import argparse
import functools
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from voxel_flow.ops import get_comprehensive_stats

DESCRIPTOR_STD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "descriptor_std.json")
COLUMNS = ("image_mmd", "seg_mmd", "image_ratio", "seg_ratio", "MMD_geo")
BANDWIDTHS = (0.25, 0.5, 1.0, 2.0, 4.0)  # times the median squared distance


def inception_features(cubes, device, stride=4):
    from pytorch_fid.inception import InceptionV3

    net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval().requires_grad_(False).to(device)
    size, feats = cubes.shape[-1], []
    for axis in (1, 2, 3):
        sections = torch.from_numpy(cubes).movedim(axis, 1)[:, ::stride].reshape(-1, 1, size, size)
        for x in sections.split(64):
            feats.append(net(x.to(device).float().expand(-1, 3, -1, -1) / 255.0)[0].flatten(1).double())
    return torch.cat(feats)


def sqdist(a, b):
    return ((a * a).sum(1, keepdim=True) + (b * b).sum(1, keepdim=True).T - 2.0 * (a @ b.T)).clamp_min_(0.0)


def image_mmd(x, y, n_median=4096):
    z = torch.cat([x, y])
    if len(z) > n_median:
        z = z[torch.randperm(len(z), generator=torch.Generator(x.device).manual_seed(0), device=x.device)[:n_median]]
    i, j = torch.triu_indices(len(z), len(z), offset=1, device=x.device)
    median, m, n = float(torch.median(sqdist(z, z)[i, j])), len(x), len(y)
    dxx, dyy, dxy, total = sqdist(x, x), sqdist(y, y), sqdist(x, y), 0.0
    for c in BANDWIDTHS:
        gamma = 1.0 / (2.0 * median * c + 1e-12)
        kxx, kyy = torch.exp(-gamma * dxx), torch.exp(-gamma * dyy)
        exx, eyy = (kxx.sum() - kxx.trace()) / (m * (m - 1)), (kyy.sum() - kyy.trace()) / (n * (n - 1))
        total += float(exx + eyy - 2 * torch.exp(-gamma * dxy).mean())
    return total


# Port of cmmd/distance.py of google-research (Copyright The Google Research Authors, Apache License 2.0, see
# LICENSE-APACHE) from JAX to PyTorch
def compute_mmd(x, y):
    gamma = 1 / (2 * 10**2)

    def k(a, b):
        sa, sb = torch.diag(a @ a.T), torch.diag(b @ b.T)
        return torch.mean(torch.exp(-gamma * (-2 * (a @ b.T) + sa.unsqueeze(1) + sb.unsqueeze(0))))

    return 1000 * (k(x, x) + k(y, y) - 2 * k(x, y))


def cubes(volumes):
    return np.stack(
        [v[:, y : y + 128, x : x + 128].transpose(2, 1, 0) for v in volumes for y in (0, 128) for x in (0, 128)]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gen")
    p.add_argument("out", help="JSON file")
    p.add_argument("--processes", type=int, default=16)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    std, features, stats = torch.tensor(list(json.load(open(DESCRIPTOR_STD)).values())), {}, {}
    with ProcessPoolExecutor(args.processes) as pool:
        for path in sorted(glob.glob(f"{args.gen}/vol_*.npy")):
            name = os.path.basename(path)[4:-4]
            seg = np.load(f"{args.gen}/seg_{name}.npz")["seg"]
            stats[name] = torch.from_numpy(np.stack(list(pool.map(get_comprehensive_stats, cubes(seg))))) / std
            features[name] = inception_features(cubes(np.load(path)), device)
    real, scores = [name for name in stats if name.startswith("real")], {}

    @functools.lru_cache(None)
    def distances(a, b):
        return image_mmd(features[a], features[b]), float(compute_mmd(stats[b], stats[a]))

    floor = {r: np.mean([distances(*sorted((r, other))) for other in real if other != r], axis=0) for r in real}
    print(f"{'set':<14}{'image MMD':>14}{'seg MMD':>14}{'image / floor':>14}{'seg / floor':>14}{'MMD_geo':>14}")
    for name in [name for name in stats if name not in real] + ["real"]:
        if name == "real":
            values, ratios = np.array(list(floor.values())), np.ones((len(real), 2))
        else:  # the reconstructions are not compared with their own images
            refs = [r for r in real if not (name.startswith("rec") and r == "real1")]
            values = np.array([distances(r, name) for r in refs])
            ratios = values / [floor[r] for r in refs]
        table = np.column_stack([values, ratios, np.sqrt(ratios.prod(1))])
        scores[name] = dict(zip(COLUMNS, table.mean(0).tolist()))
        print(f"{name:<14}" + "".join(f"{m:14.3f}" for m in scores[name].values()))
    json.dump(scores, open(args.out, "w"), indent=1)
