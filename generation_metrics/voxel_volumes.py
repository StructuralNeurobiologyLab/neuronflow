"""Volumes of the high-resolution stage of the j0126 voxel-space diffusion model without any condition."""

import argparse
import os

import numpy as np
from pytorch_lightning import seed_everything

from neuronflow.model import run_path
from voxel_diffusion.diffusion import generate, network

SHAPE = (256, 256, 256)  # the size of the training crops
MIDDLE = slice(64, 192)  # sections that are measured

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("--n", type=int, default=32)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    net, volumes = network(True, run_path("voxel_diffusion/j0126_high_res.ckpt")), []
    nothing = np.zeros(SHAPE, np.uint64), np.zeros(SHAPE, np.float32)
    for seed in range(args.n):
        seed_everything(seed)
        image = generate(net, *nothing, guidance=-1.0)  # -1: only the prediction without the condition
        volumes.append(np.round(np.clip(image, 0, 1) * 255).astype(np.uint8).transpose(2, 1, 0)[MIDDLE])
        np.save(f"{args.out}/vol_gen_voxel.npy", np.stack(volumes))
