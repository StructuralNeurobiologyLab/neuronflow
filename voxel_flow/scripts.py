"""Zoom levels and shape statistics of the training data."""

import argparse
import itertools
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import zarr
from tqdm import tqdm

from voxel_flow import ops
from voxel_flow.data import open_array, random_crop, read

CHUNK = 256


def blocks(shape, size):
    for start in itertools.product(*(range(0, n, size) for n in shape)):
        yield tuple(slice(s, min(s + size, n)) for s, n in zip(start, shape))


def pyramids(args):
    arrays = {"img": open_array(args.img, "img"), "seg": open_array(args.seg, "seg")}
    for s in args.scales:
        shape = tuple(n // s for n in arrays["seg"].shape)
        path = f"{args.out_dir}/{args.name}_ds{s}.zarr"
        if min(shape) < args.patch:
            print(f"[pyramids] {args.name}: no level {s}, {shape} is smaller than a training crop")
            continue
        chunk = min(CHUNK, 1024 // s, *shape)
        root = zarr.open_group(path, mode="w-", zarr_format=2)
        for key, array in arrays.items():
            out = root.create_array(key, shape=(8, *shape), chunks=(1, chunk, chunk, chunk), dtype=array.dtype)
            for block in tqdm(list(blocks(shape, chunk)), desc=f"{path} {key}"):
                x = read(array, tuple(slice(b.start * s, b.stop * s) for b in block))
                for phase, (i, j, k) in enumerate(itertools.product((0, s // 2), repeat=3)):
                    out[(phase, *block)] = x[i::s, j::s, k::s]


def random_crops(path, key, patch, n, seed):
    array, rng = open_array(path, key), np.random.default_rng(seed)
    return [read(array, random_crop(path, array.shape[:3], patch, rng)) for _ in range(n)]


def descriptors(paths, args, n, seed):
    crops = []
    for i, path in enumerate(paths):
        crops += random_crops(path, "seg", args.patch, n // len(paths) + (i < n % len(paths)), seed + 17 * i)
    with ThreadPoolExecutor(8) as pool:
        rows = pool.map(ops.get_comprehensive_stats, crops)
        return torch.from_numpy(np.stack(list(rows)))


def stats(args):
    train, val = (
        descriptors(paths.split(","), args, args.samples, args.seed + i)
        for i, paths in enumerate((args.data_train, args.data_val))
    )
    std = train.std(dim=0)
    std[std == 0] = 1.0
    os.makedirs(args.out_dir, exist_ok=True)
    torch.save(
        {"train_embs": train, "val_embs": val, "train_mean": train.mean(dim=0), "train_std": std},
        f"{args.out_dir}/embedding_stats_{args.patch}.pt",
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = ap.add_subparsers(required=True)

    def command(fn):
        p = sub.add_parser(fn.__name__, help=fn.__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        p.set_defaults(fn=fn)
        return p

    p = command(pyramids)
    p.add_argument("--name", required=True, help="name of the store, e.g. h01_train")
    p.add_argument("--img", required=True)
    p.add_argument("--seg", required=True)
    p.add_argument("--out_dir", required=True, help="'pyramids' next to the store, where the data loader looks")
    p.add_argument("--scales", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--patch", type=int, default=128, help="edge length of the training crops")
    p = command(stats)
    p.add_argument("--data_train", required=True, help="store, or comma-separated list")
    p.add_argument("--data_val", required=True)
    p.add_argument("--out_dir", default="data")
    p.add_argument("--samples", type=int, default=256, help="crops per split")
    p.add_argument("--patch", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
