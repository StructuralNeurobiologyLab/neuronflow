"""Training blocks, their latents, and the untrained transformer."""

import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import zarr
from scipy import ndimage

from neuronflow.model import Transformer, load_autoencoder, run_path, to_unit
from training.blocks import DATA, MULTI, oriented
from zebra_finch.volumes import read_j0126

LISTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "block_lists")
SOURCES = os.environ.get("NF_SOURCES", run_path("sources"))
SHAPE = (256, 512, 512)
STRETCH = ((32, 162), (143, 245))  # the two rounded steps used for training


def new_blocks(path, shape, dtype=np.uint8):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return np.lib.format.open_memmap(f"{path}.npy", mode="w+", dtype=dtype, shape=shape)


def read_j0126_block(corner, shape=SHAPE):
    lo = 128 * np.array(corner)[::-1]
    block = read_j0126(lo, lo + shape)
    assert block.any(), f"no raw data at cube {corner}"
    return block


def j0126(args):
    if args.name == "test_block":
        new_blocks(f"{DATA}/test_block", (512,) * 3)[:] = read_j0126_block((40, 40, 20), (512,) * 3)
        return
    origins = json.load(open(f"{LISTS}/{args.name}.json"))["origins_xyz_cubes"]
    out = new_blocks(f"{DATA}/{args.name}", (len(origins), *SHAPE))
    with ProcessPoolExecutor(args.processes) as pool:
        for i, block in enumerate(pool.map(read_j0126_block, origins)):
            out[i] = block
    json.dump(dict(origins_xyz_cubes=origins, n=len(origins)), open(f"{DATA}/{args.name}.json", "w"))


class LabelledBlocks:
    def __init__(self, args):
        self.source, self.gap = f"{SOURCES}/{args.dataset}_{args.split}", args.gap
        meta = json.load(open(f"{self.source}/meta.json"))
        self.size, voxel_size = meta["shape"][::-1], meta["resolution_nm"][::-1]
        if args.dataset == "j0126":
            voxel_size = (20, 10, 10)
        z_factor = 1
        while z_factor < args.level and voxel_size[0] * z_factor < voxel_size[2] * args.level:
            z_factor *= 2
        self.factors = np.array((z_factor, args.level, args.level))
        self.voxel_size, self.dtype = np.array(voxel_size) * self.factors, np.uint32 if args.level == 4 else np.uint16

    def origins(self):
        sizes = zip(self.size, (SHAPE * self.factors).tolist())
        return list(itertools.product(*(range(0, size - n + 1, 256) for size, n in sizes)))

    def __call__(self, origin):
        box = tuple(slice(o, o + int(n)) for o, n in zip(origin, SHAPE * self.factors))[::-1]
        image, seg = (zarr.open(f"{self.source}/{name}.zarr", mode="r") for name in ("img", "seg"))
        image = np.asarray(image[(*box, 0)] if image.ndim == 4 else image[box]).transpose(2, 1, 0)
        if (image == 0).mean() > 0.05:
            return None
        centres = tuple(slice(s.start + int(f) // 2, s.stop, int(f)) for s, f in zip(box, self.factors[::-1]))
        labels = np.asarray(seg[centres]).transpose(2, 1, 0)
        if (labels > 0).mean() < 0.3:
            return None
        fz, fy, fx = self.factors
        if fx > 1:
            parts = [
                part.reshape(16, fz, 512, fy, 512, fx).mean((1, 3, 5), dtype=np.float32) for part in np.split(image, 16)
            ]
            image = np.concatenate([part.round().astype(np.uint8) for part in parts])
        ids = np.unique(labels)
        labels = np.searchsorted(ids[ids > 0], labels, side="right")
        if self.gap:
            size = np.where(self.voxel_size < 2 * min(self.voxel_size), 3, 1)
            lowest = ndimage.minimum_filter(np.where(labels > 0, labels, len(ids)), size)
            labels[ndimage.maximum_filter(labels, size) > lowest] = 0
        return None if labels.max() > np.iinfo(self.dtype).max else (origin, image, labels.astype(self.dtype))


def blocks(args):
    read, name = LabelledBlocks(args), f"{MULTI}/{args.dataset}_{args.split}_L{args.level}"
    origins = read.origins()
    np.random.default_rng(1000 * args.level + (0 if args.split == "train" else 99)).shuffle(origins)
    if (args.split, args.level) == ("val", 1):  # scores depend on the order of these blocks
        origins = json.load(open(f"{LISTS}/val_blocks.json")).get(args.dataset, origins)
    if os.path.exists(f"{name}.npy.stretched"):
        os.remove(f"{name}.npy.stretched")
    images, segs, kept = new_blocks(name, (args.n, *SHAPE)), new_blocks(name + "_seg", (args.n, *SHAPE), read.dtype), []
    with ProcessPoolExecutor(args.processes) as pool:
        for i in range(0, len(origins), args.processes):
            found = [b for b in pool.map(read, origins[i : i + args.processes]) if b]
            for origin, image, labels in found[: args.n - len(kept)]:
                images[len(kept)], segs[len(kept)] = image, labels
                kept.append(origin)
            if len(kept) == args.n:
                break
    if not kept:
        os.remove(f"{name}.npy")
        os.remove(f"{name}_seg.npy")
        sys.exit(f"no block written: needs {SHAPE * read.factors} voxels (z, y, x), 30 % labelled, at most 5 % black")
    json.dump(
        dict(n=len(kept), resolution_nm_zyx=read.voxel_size.tolist(), origins_mag1_zyx=kept), open(f"{name}.json", "w")
    )
    print(f"{name}: {len(kept)} of {args.n} blocks")


def stretch(args):
    for path in args.files:
        if os.path.exists(path + ".stretched"):
            print(path, "is already stretched")
            continue
        images = np.load(path, mmap_mode="r")
        out = new_blocks(path + ".tmp", images.shape)
        for i, image in enumerate(images):
            for lo, hi in STRETCH:
                image = np.clip(np.round((image.astype(np.float32) - lo) / (hi - lo) * 255), 0, 255)
            out[i] = image.astype(np.uint8)
        out.flush()
        os.replace(path + ".tmp.npy", path)
        open(path + ".stretched", "w").close()


@torch.no_grad()
def encode(encoder, block, tile=32, margin=4):
    out = np.empty((16, 64, 64, 64), np.float16)
    for corner in np.ndindex(2, 2, 2):
        lo = [tile * c for c in corner]
        a, b = [max(0, x - margin) for x in lo], [min(64, x + tile + margin) for x in lo]
        x = block[tuple(slice(f * i, f * j) for f, i, j in zip((4, 8, 8), a, b))]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            latent = encoder(to_unit(torch.from_numpy(np.ascontiguousarray(x))[None].cuda()))[0, :16].half().cpu()
        inner = tuple(slice(i - j, i - j + tile) for i, j in zip(lo, a))
        out[(slice(None), *(slice(i, i + tile) for i in lo))] = latent[(slice(None), *inner)].numpy()
    return out


def latents(args):
    folder = MULTI if args.multi else DATA
    n, path = json.load(open(f"{folder}/{args.name}.json"))["n"], f"{folder}/lat_{args.name}"
    if args.part:
        first, step = (int(t) for t in args.part.split("/"))
        encoder = load_autoencoder(args.vae, "cuda").enc
        images, out = np.load(f"{folder}/{args.name}.npy", mmap_mode="r"), np.load(path + ".npy", mmap_mode="r+")
        for v in range(args.nvar):
            for i in range(first, n, step):
                out[i, v] = encode(encoder, oriented(images[i], v))
            out.flush()
            print(f"part {args.part}: variant {v} done", flush=True)
    elif args.stats:
        out = np.load(path + ".npy", mmap_mode="r")
        chosen = sorted(np.random.default_rng(0).choice(n, min(n, 200), replace=False))
        x = torch.from_numpy(np.stack([out[i, 0, :, ::2, ::2, ::2] for i in chosen]).astype(np.float32))
        stats = dict(mean=x.mean((0, 2, 3, 4)).tolist(), std=x.std((0, 2, 3, 4)).tolist(), vae=args.vae)
        json.dump(stats, open(path + ".json", "w"), indent=1)
    else:
        new_blocks(path, (n, args.nvar, 16, 64, 64, 64), np.float16)


def random_init(args):
    torch.manual_seed(1000 * args.seed)
    net = Transformer(inpainting=True)
    torch.manual_seed(1234 + args.seed)
    zero_start = ("mod_out", "t_proj.1", "out.", "cond_embed")
    for name, p in net.named_parameters():
        if name.endswith(".mod") or name.startswith(zero_start):
            torch.nn.init.normal_(p, 0.0, 0.02)
    os.makedirs(os.path.dirname(run_path(args.out)), exist_ok=True)
    torch.save(dict(ema=net.state_dict(), step=0), run_path(args.out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = {}
    for f in (j0126, blocks, stretch, latents, random_init):
        p[f] = sub.add_parser(f.__name__)
        p[f].set_defaults(function=f)
    p[j0126].add_argument("name")
    p[blocks].add_argument("dataset")
    p[blocks].add_argument("split", choices=("train", "val"))
    p[blocks].add_argument("level", type=int, choices=(1, 2, 4))
    p[blocks].add_argument("n", type=int, help="number of blocks")
    p[blocks].add_argument("--gap", action="store_true", help="remove labels next to other ones (touching neurons)")
    for f in (j0126, blocks):
        p[f].add_argument("--processes", type=int, default=32)
    p[stretch].add_argument("files", nargs="+")
    p[latents].add_argument("name", help="name of the blocks; without --part and --stats an empty file is created")
    p[latents].add_argument("--part", help="i/n: this process encodes every n-th block from block i on")
    p[latents].add_argument("--stats", action="store_true")
    p[latents].add_argument("--multi", action="store_true", help="blocks in NF_MULTI instead of NF_ROOT/data")
    p[latents].add_argument("--vae", default="runs/vae3d_rec/vae_ema.pt")
    p[latents].add_argument("--nvar", type=int, default=8, help="orientation variants")
    p[random_init].add_argument("out")
    p[random_init].add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.function(args)
