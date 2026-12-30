"""BANIS affinities of the j0126 volume: affq.zarr for the threshold search, aff6.zarr for the mutex watershed."""

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import zarr
from zarr.codecs import BloscCodec

from cotraining.patches import PATCH, grid_of
from zebra_finch.volumes import inside_images

from BANIS import BANIS  # isort: skip
from infer import open_raw  # isort: skip
from inference import get_coordinates, get_single_pred_weight  # isort: skip

TILE, COLUMN, BAND = 128, 2048, 512
SCALE = 1024
LONG_RANGE = [10, 10, 10]  # x, y, z; --long_range of BANIS


def columns(shape):
    return [(x, y) for x in range(0, shape[0], COLUMN) for y in range(0, shape[1], COLUMN)]


def bands(shape):
    return list(range(0, shape[2], BAND))


def done_bands(out):
    folder = os.path.join(out, "done_bands")
    return set(os.listdir(folder)) if os.path.isdir(folder) else set()


def init(args):
    shape = tuple(int(s) for s in open_raw(args.raw).shape)
    n = [i + 1 for i in max(grid_of(shape))]
    os.makedirs(f"{args.out}/done_bands")
    compressor = BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")
    q = zarr.create_array(
        f"{args.out}/affq.zarr",
        shape=(*n, 4, *[PATCH + 1] * 3),
        chunks=(1, 1, 1, 4, *[PATCH + 1] * 3),
        shards=(4, 4, 1, 4, *[PATCH + 1] * 3),
        dtype="uint16",
        fill_value=0,
        compressors=compressor,
    )
    q.attrs["volume_shape"] = shape
    if args.aff6:
        aff6 = zarr.create_array(
            f"{args.out}/aff6.zarr",
            shape=(6, *shape),
            chunks=(6, 256, 256, 256),
            shards=(6, 512, 512, 512),
            dtype="float16",
            fill_value=0,
            compressors=compressor,
        )
        aff6.attrs["long_range"] = LONG_RANGE
    meta = dict(raw=os.path.abspath(args.raw), ckpt=os.path.abspath(args.ckpt), volume_shape=shape, aff6=args.aff6)
    json.dump(meta, open(f"{args.out}/predict_meta.json", "w"), indent=1)


class ColumnPredictor:
    def __init__(self, net, raw, column, dev):
        self.net, self.raw, self.dev = net, raw, dev
        self.own = [(c, min(c + COLUMN, n)) for c, n in zip(column, raw.shape)]
        self.lo, self.hi = zip(*((max(0, a - 1), b) for a, b in self.own))
        t = np.array(sorted(get_coordinates(raw.shape, TILE, do_overlap=True)))
        t = t[((t[:, :2] + TILE > self.lo) & (t[:, :2] < self.hi)).all(1)]
        self.tiles = t[np.lexsort((t[:, 1], t[:, 0], t[:, 2]))]
        self.weight = torch.from_numpy(get_single_pred_weight(True, TILE)).to(dev)

    @torch.no_grad()
    def predict(self, cubes):
        x = torch.from_numpy(cubes).to(self.dev) / 255.0
        with torch.autocast("cuda", dtype=torch.float16):
            y = self.net(x)
        return torch.sigmoid(0.2 * y.float())[:, :6] * self.weight

    def add_tiles(self, z_from, z_to, total, weight, z0, batch=4):
        (x0, y0), (x1, y1), depth = self.lo, self.hi, weight.shape[-1]
        layer = torch.zeros((6, x1 - x0, y1 - y0, TILE), device=self.dev)
        layer_weight = torch.zeros(layer.shape[1:], device=self.dev)
        for z in np.unique(self.tiles[(self.tiles[:, 2] >= z_from) & (self.tiles[:, 2] < z_to), 2]).tolist():
            tiles = self.tiles[self.tiles[:, 2] == z, :2]
            origin = tiles.min(0)
            (xa, ya), (xb, yb) = origin.tolist(), tiles.max(0).tolist()
            image = np.asarray(self.raw[xa : xb + TILE, ya : yb + TILE, z : z + TILE])
            layer.zero_()
            layer_weight.zero_()
            for i in range(0, len(tiles), batch):
                cubes = np.zeros((batch, 1, TILE, TILE, TILE), np.float32)
                for cube, (x, y) in zip(cubes, tiles[i : i + batch] - origin):
                    cube[0] = image[x : x + TILE, y : y + TILE]
                for p, (x, y) in zip(self.predict(cubes), tiles[i : i + batch]):
                    xs, ys = slice(max(x, x0), min(x + TILE, x1)), slice(max(y, y0), min(y + TILE, y1))
                    there = slice(xs.start - x0, xs.stop - x0), slice(ys.start - y0, ys.stop - y0)
                    here = slice(xs.start - x, xs.stop - x), slice(ys.start - y, ys.stop - y)
                    layer[(slice(None), *there)] += p[(slice(None), *here)]
                    layer_weight[there] += self.weight[here]
            a, b = max(z, z0), min(z + TILE, z0 + depth)
            total[..., a - z0 : b - z0] += layer[..., a - z : b - z].cpu().numpy()
            weight[..., a - z0 : b - z0] += layer_weight[..., a - z : b - z].cpu().numpy()

    def affinities(self, total, weight, z0, z1, all_channels, step=64):
        aff = np.empty((*total.shape[:3], z1 - z0), np.float16) if all_channels else None
        q = np.empty((4, *total.shape[1:3], z1 - z0), np.uint16)
        for a in range(z0, z1, step):
            b = min(z1, a + step)
            sections = slice(a - z0, b - z0)
            w = torch.from_numpy(weight[..., sections].copy()).to(self.dev)
            keep = inside_images(self.raw, [*self.lo, a], [*self.hi, b], self.dev)
            highest = torch.zeros_like(w)
            for c in range(6):
                x = torch.from_numpy(total[c][..., sections].copy()).to(self.dev) / torch.where(w == 0, 1.0, w)
                x = torch.nan_to_num(x, posinf=0.0, neginf=0.0).clamp(0.0, 1.0) * keep
                highest = torch.maximum(highest, x)
                if all_channels:
                    aff[c][..., sections] = x.half().cpu().numpy()
                if c < 3:
                    q[c][..., sections] = torch.floor(x * SCALE).int().cpu().numpy()
            q[3][..., sections] = torch.floor(highest * SCALE).int().cpu().numpy()
        return aff, q


def write_patches(store, q, lo, own, z, z_end):
    box = [*own, (z, z_end)]
    grid = [range(a, b, PATCH) for a, b in box[:2]]
    block = np.zeros((len(grid[0]), len(grid[1]), 4, *[PATCH + 1] * 3), np.uint16)
    for i, x in enumerate(grid[0]):
        for j, y in enumerate(grid[1]):
            source, target = [], []
            for a, end, first in zip((x, y, z), (own[0][1], own[1][1], z_end), lo):
                start, stop = max(0, a - 1), min(a + PATCH, end)
                source.append(slice(start - first, stop - first))
                target.append(slice(start - a + 1, stop - a + 1))
            block[(i, j, slice(None), *target)] = q[(slice(None), *source)]
    i, j = own[0][0] // PATCH, own[1][0] // PATCH
    store[i : i + len(grid[0]), j : j + len(grid[1]), z // PATCH] = block


def predict(args):
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.benchmark = True
    meta = json.load(open(f"{args.out}/predict_meta.json"))
    raw, shape, dev = open_raw(meta["raw"]), meta["volume_shape"], torch.device("cuda")
    store = zarr.open(f"{args.out}/affq.zarr", mode="r+")
    aff6 = zarr.open(f"{args.out}/aff6.zarr", mode="r+") if meta["aff6"] else None
    torch.serialization.add_safe_globals([defaultdict, float])  # stored by BANIS in new checkpoints
    net = BANIS.load_from_checkpoint(meta["ckpt"], map_location="cpu").model
    net = torch.compile(getattr(net, "_orig_mod", net).to(dev).eval())
    for column in columns(shape)[args.task :: args.n_tasks]:
        predictor, carry = ColumnPredictor(net, raw, column, dev), None
        for z in bands(shape):
            name = f"{column[0]}_{column[1]}_{z}"
            if name in done_bands(args.out):
                carry = None
                continue
            z0, z1 = max(0, z - 1), min(z + BAND, shape[2])
            size = [b - a for a, b in zip(predictor.lo, predictor.hi)]
            total = np.zeros((6, *size, z1 + TILE - z0), np.float32)
            weight = np.zeros(total.shape[1:], np.float32)
            if carry:
                total[..., : carry[0].shape[-1]], weight[..., : carry[1].shape[-1]] = carry
            elif z > 0:
                predictor.add_tiles(z - TILE, z, total, weight, z0)
            predictor.add_tiles(z, z1, total, weight, z0)
            aff, q = predictor.affinities(total, weight, z0, z1, meta["aff6"])
            if aff6 is not None:
                (xa, xb), (ya, yb) = predictor.own
                aff6[:, xa:xb, ya:yb, z:z1] = aff[:, xa - predictor.lo[0] :, ya - predictor.lo[1] :, z - z0 :]
            write_patches(store, q, (*predictor.lo, z0), predictor.own, z, z1)
            carry = total[..., z1 - 1 - z0 :].copy(), weight[..., z1 - 1 - z0 :].copy()
            open(f"{args.out}/done_bands/{name}", "w").close()
            print(f"column {column}, sections {z}-{z1} done", flush=True)


def check_patch(out, raw_path, patch, box):
    q, raw = np.asarray(zarr.open(f"{out}/affq.zarr", mode="r")[patch])[:, 1:, 1:, 1:], open_raw(raw_path)
    image = np.asarray(raw[tuple(slice(a, b) for a, b in box)])
    if ((image != 0) & (image != 255)).mean() > 0.01 and not q[3].any():
        if inside_images(raw, *zip(*box), "cpu").float().mean() > 0.01:
            return "empty over tissue"
    saturated = (q[(slice(3), *(slice(b - a) for a, b in box))] == SCALE).any(0)
    for axis in range(3):
        layers = np.moveaxis(saturated, axis, 0)
        if max(layers[i : i + 32].mean() for i in range(0, len(layers), 32)) > 0.05:
            return "saturated"


def check(args):
    meta = json.load(open(f"{args.out}/predict_meta.json"))
    shape = meta["volume_shape"]
    if missing := {f"{x}_{y}_{z}" for x, y in columns(shape) for z in bands(shape)} - done_bands(args.out):
        sys.exit(f"{len(missing)} bands are not predicted, e.g. {sorted(missing)[0]}")
    grid = grid_of(shape)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {p: pool.submit(check_patch, args.out, meta["raw"], p, box) for p, box in grid.items()}
        failed = {p: job.result() for p, job in jobs.items() if job.result()}
    sys.exit(f"{len(failed)} of {len(grid)} patches failed: {failed}" if failed else 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["init", "predict", "check"])
    p.add_argument("out", help="folder of the run, e.g. EVALS/syn010/s0")
    p.add_argument("--ckpt", help="init: Lightning checkpoint")
    p.add_argument("--raw", default=os.environ.get("NF_J0126_RAW_ZARR"), help="init: raw images (x, y, z), uint8 zarr")
    p.add_argument("--aff6", action="store_true", help="init: also store six affinities, for the mutex watershed")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--n_tasks", type=int, default=1)
    p.add_argument("--workers", type=int, default=60, help="check: processes")
    args = p.parse_args()
    {"init": init, "predict": predict, "check": check}[args.step](args)
