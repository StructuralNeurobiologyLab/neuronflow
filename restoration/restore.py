"""Restoration of missing sections in j0126, or of thick sections in FIB-25 (whose segmentation must have no gaps)."""

import argparse
import json
import os

import cc3d
import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import CubicSpline
from scipy.stats import t as student
from skimage.metrics import peak_signal_noise_ratio, structural_similarity, variation_of_information

from neuronflow.model import run_path
from restoration import gan
from voxel_diffusion.diffusion import network, sample

SIZE, COARSE = 256, 102  # 8 nm and 20 nm sections per cube
J0126 = [
    (444, 789, 5444),
    (444, 3552, 0),
    (444, 7104, 5444),
    (444, 3947, 5444),
    (444, 8683, 2722),
    (444, 3552, 1944),
    (444, 10262, 3888),
    (10000, 5525, 2722),
    (10000, 10262, 5444),
    (10000, 7499, 0),
    (10000, 1973, 2722),
    (10000, 5525, 388),
    (10000, 2368, 4666),
    (10000, 1973, 777),
    (3469, 444, 0),
    (6938, 444, 0),
    (3469, 444, 1944),
    (6938, 444, 1944),
    (4240, 444, 3110),
    (5782, 444, 1555),
    (5396, 10000, 2722),
    (385, 10000, 5444),
    (1927, 10000, 2722),
    (8866, 10000, 2722),
    (5396, 10000, 4666),
    (1927, 10000, 777),
    (5396, 5525, 0),
    (5396, 394, 0),
    (2312, 2762, 0),
    (8095, 7894, 0),
    (2698, 7894, 0),
    (8095, 2762, 0),
]
FIB25_URL = "https://open-neurodata.s3.amazonaws.com/funke/fib25/testing/ground_truth/data.n5/volumes/raw/"
FIB25 = [
    (3905, 3212, 4514),
    (3161, 2875, 4423),
    (2912, 2576, 4449),
    (3857, 3225, 4592),
    (3461, 3181, 4603),
    (3750, 3208, 4520),
    (3533, 3518, 4469),
    (3861, 3247, 4416),
]


class MissingSections:
    """Every second section is missing."""

    cubes, metrics = J0126, ("VOI", "PSNR (dB)")

    def __init__(self, model, args):
        from BANIS import BANIS

        from downloads.fetch import J0126 as PUBLIC, layer

        self.model, self.method, self.seeds = model, args.method, args.seeds
        self.raw = layer(PUBLIC + "rawdata_realigned")[..., 0]
        self.net = BANIS.load_from_checkpoint(run_path(args.banis), map_location="cuda").eval()

    def restore(self, cube):
        zeros, linear, cubic = cube.copy(), cube.copy(), cube.copy()
        zeros[..., 1::2] = 0
        linear[..., 1:-1:2] = 0.5 * (cube[..., :-2:2] + cube[..., 2::2])
        linear[..., -1] = cube[..., -2]
        cubic[..., 1::2] = CubicSpline(np.arange(0, SIZE, 2.0), cube[..., ::2], axis=2)(np.arange(1, SIZE, 2.0))
        x = torch.from_numpy(cube)[None, None].cuda()
        given = torch.ones_like(x, dtype=torch.bool)
        given[..., 1::2] = False
        restored = []
        for seed in range(self.seeds if self.method == "diffusion" else 0):
            torch.manual_seed(seed)
            y = sample(self.model, torch.where(given, x, torch.randn_like(x)), fixed=given, passes=3)
            restored.append(y[0, 0].float().cpu().numpy())
        if self.method == "gan":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = self.model(torch.from_numpy(linear)[None, None].cuda()).float().clamp(0, 1)
            restored.append(torch.where(given, x, y)[0, 0].cpu().numpy())
        return {"zeros": [zeros], "linear": [linear], "cubic": [cubic], self.method: restored}

    def segment(self, cube):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = self.net(torch.from_numpy(cube.astype(np.float32))[None, None].cuda())[0, :3]
        inside = (torch.sigmoid(0.2 * logits.float()) > 0.8).all(0)[32:-32, 32:-32, 32:-32]
        return cc3d.connected_components(inside.cpu().numpy(), connectivity=6)

    def score(self, cube, x):
        errors = (cube[..., 1::2] - np.clip(x[..., 1::2], 0, 1)) ** 2
        a, b = self.segment(cube), self.segment(x)
        return variation_of_information(a[a > 0], b[a > 0]).sum(), (-10 * np.log10(errors.mean((0, 1)))).mean()


class AxialSuperResolution:
    cubes, metrics = FIB25, ("PSNR (dB)", "SSIM")

    def __init__(self, model, args):
        import tensorstore as ts

        self.model, self.raw = model, ts.open({"driver": "n5", "kvstore": FIB25_URL}).result()

    def restore(self, cube):
        coarse = F.interpolate(torch.from_numpy(cube).reshape(-1, 1, SIZE).cuda(), size=COARSE, mode="area")
        linear = F.interpolate(coarse, size=SIZE, mode="linear", align_corners=False).reshape(1, 1, *cube.shape)
        centres = (np.arange(COARSE) + 0.5) * SIZE / COARSE - 0.5
        cubic = CubicSpline(centres, coarse.reshape(SIZE, SIZE, COARSE).cpu().numpy(), axis=2)(np.arange(SIZE))
        torch.manual_seed(0)
        cond = torch.cat([torch.zeros(1, 11, *cube.shape, device="cuda"), linear], 1)  # no segmentation
        restored = sample(self.model, torch.randn(1, 1, *cube.shape, device="cuda"), cond, steps=5)
        linear, restored = (x[0, 0].float().cpu().numpy() for x in (linear, restored))
        return dict(linear=[linear], cubic=[cubic], diffusion=[restored])

    def score(self, cube, x):
        planes = [(cube[:, y], np.clip(x[:, y], 0, 1)) for y in range(0, SIZE, 16)]
        return [
            np.mean([f(a, b, data_range=1.0) for a, b in planes])
            for f in (peak_signal_noise_ratio, structural_similarity)
        ]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("missing", "axial"))
    p.add_argument("out", help="folder for scores.json and the volumes")
    p.add_argument("--banis", help="missing: BANIS checkpoint, with BANIS (45c981f) on the PYTHONPATH")
    p.add_argument("--method", choices=("diffusion", "gan"), default="diffusion", help="missing: model")
    p.add_argument("--cubes", type=int, help="only the first cubes")
    p.add_argument("--seeds", type=int, default=2, help="missing: diffusion samples per cube")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = {"missing": "voxel_diffusion/j0126_high_res.ckpt", "axial": "fib25/fib25_axial_sr.ckpt"}[args.task]
    model = gan.load() if args.method == "gan" else network(True, run_path(path))
    task, scores = {"missing": MissingSections, "axial": AxialSuperResolution}[args.task](model, args), {}
    for corner in task.cubes[: args.cubes]:
        cube = np.asarray(task.raw[tuple(slice(c, c + SIZE) for c in corner)].read().result()).astype(np.float32) / 255
        restored = task.restore(cube)
        np.savez_compressed(
            f"{args.out}/{'_'.join(map(str, corner))}.npz",
            original=cube,
            **{name: versions[0].astype(np.float32) for name, versions in restored.items()},
        )
        for name, versions in restored.items():
            scores.setdefault(name, []).append(np.mean([task.score(cube, x) for x in versions], 0).tolist())
        print(corner, {name: np.round(v[-1], 3).tolist() for name, v in scores.items()}, flush=True)
        json.dump(scores, open(f"{args.out}/scores.json", "w"), indent=1)
    for name, v in scores.items():
        v = np.array(v)
        half = student.ppf(0.975, len(v) - 1) * v.std(0, ddof=1) / len(v) ** 0.5 if len(v) > 1 else [np.nan] * 2
        print(name, ", ".join(f"{m} {x:.3f} +- {h:.3f}" for m, x, h in zip(task.metrics, v.mean(0), half)))


if __name__ == "__main__":
    main()
