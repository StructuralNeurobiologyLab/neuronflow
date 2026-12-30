"""Images for the segmentation of a NISB cube, or for any data.zarr/seg (x, y, z), by two diffusion models in a row."""

import argparse
import os
import pickle

import numpy as np
import zarr
from pytorch_lightning import seed_everything
from scipy.ndimage import zoom

from neuronflow.model import run_path
from voxel_diffusion.diffusion import generate, network


def cascade(low, high, seg, steps=100, guidance=(0.0, 0.0), seed=0, tile=256, in_order=True):
    shape = seg.shape
    seg = np.pad(seg, [(0, -n % 64 if n < 4 * tile else 0) for n in shape])  # the network halves a tile four times
    seed_everything(seed)
    coarse = generate(low, seg[::4, ::4, ::4], None, steps, guidance[0], 3, tile, in_order=in_order)
    for axis in range(3):
        coarse = coarse.repeat(4, axis)
    seed_everything(seed)
    image = generate(
        high, seg, coarse[tuple(slice(n) for n in seg.shape)], steps, guidance[1], 1, tile, in_order=in_order
    )
    return image[tuple(slice(n) for n in shape)]


def alternate(block):
    """guidance -0.5 and 0 in blocks of this many voxels in turn"""

    def at(scale):
        return lambda corner: -0.5 if sum((c + 128) * scale // block for c in corner) % 2 else 0.0

    return at(4), at(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("cube", help="folder with data.zarr/seg and skeleton.pkl, e.g. NISB/base/train/seed0")
    p.add_argument("out", help="folder of the new cube")
    p.add_argument("--models", default="voxel_diffusion/j0126", help="..._low_res.ckpt and ..._high_res.ckpt")
    p.add_argument("--guidance", type=float, default=0.0)
    p.add_argument("--alternate", type=int, default=0, help="guidance -0.5 and 0 in blocks of this many voxels")
    p.add_argument("--z_scale", type=float, default=1.0, help="stretch the segmentation; NISB to H01: 0.60606 (20/33)")
    p.add_argument("--size", type=int, nargs=3, help="only this corner of the cube")
    p.add_argument("--steps", type=int, default=100, help="diffusion steps")
    p.add_argument("--tile", type=int, default=256)
    p.add_argument("--unsorted", action="store_true", help="tile order of NISB liconn and the H01 images")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    box = tuple(slice(n) for n in args.size or [None] * 3)
    seg = zarr.open(f"{args.cube}/data.zarr", mode="r")["seg"][box]
    if args.z_scale != 1:
        seg = zoom(seg, (1, 1, args.z_scale), order=0, prefilter=False)
    guidance = alternate(args.alternate) if args.alternate else (args.guidance,) * 2
    low, high = (network(name == "high", run_path(f"{args.models}_{name}_res.ckpt")) for name in ("low", "high"))
    image = cascade(low, high, seg, args.steps, guidance, args.seed, args.tile, not args.unsorted)
    os.makedirs(args.out, exist_ok=True)
    group = zarr.open_group(f"{args.out}/data.zarr", mode="w", zarr_format=2)
    group.create_array("seg", data=seg.astype(np.uint32), chunks=(256,) * 3)
    image = np.round(np.clip(image[..., None], 0, 1) * 255).astype(np.uint8)
    group.create_array("img", data=image, chunks=(256, 256, 256, 1))
    if os.path.exists(f"{args.cube}/skeleton.pkl") and not args.size:
        skeletons = pickle.load(open(f"{args.cube}/skeleton.pkl", "rb"))
        for node in skeletons:
            x, y, z = skeletons.nodes[node]["index_position"]
            skeletons.nodes[node]["index_position"] = np.array([x, y, round(z * args.z_scale)])
        pickle.dump(skeletons, open(f"{args.out}/skeleton.pkl", "wb"))
