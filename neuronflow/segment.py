"""The steps of run.py for clusters and very large volumes: predict, work, solve, write. Coordinates: (z, y, x) in voxels.

NF_ROOT        folder of the weights (runs/multi_aff/ema.pt, runs/vae_multi_gan/vae_ema.pt)
NF_OUT         output; 10 GB per gigavoxel. After a killed process: stop all, delete NF_OUT/claims, start again
NF_VOLUME      zarr array or .npy file, uint8, dark membranes on a bright background, mean 120 to 155
NF_VOXEL_SIZE  nm; z,y,x
NF_CKPT        another model than runs/multi_aff/ema.pt
NF_TOKEN       data set that the images resemble: h01, microns, hemibrain, j0126, j0251 or liconn (default: none)
NF_BIAS_LONG   -0.7 joins more, -0.95 cuts more (default: -0.85)
NF_TILES       z0,z1,y0,y1,x0,x1: only these tiles of 96 x 160 x 160 voxels; the same for all four steps
"""

import argparse
import glob
import itertools
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from multiprocessing import get_context

import h5py
import numpy as np
import zarr
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from neuronflow import model
from neuronflow.volumes import LEVELS, drop_small, mutex_watershed, open_level, write_coarse_levels, write_region

TILE, MARGIN = (96, 160, 160), (16, 48, 48)
KEPT = tuple(slice(m, m + t) for m, t in zip(MARGIN, TILE))
BLOCK, SHIFTS = (96, 256, 256), [(0, 0, 0), (48, 128, 128), (24, 64, 64)]
BACKGROUND, SCALE_LONG, MIN_BLOCK_VOXELS = 0.3, 0.85, 50
MIN_COVERAGE, MIN_SHARED, MIN_VOXELS = 0.9, 50, 1000
REGION = 1024


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def box(lo, hi):
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


@lru_cache(None)
def open_image(path):
    return np.load(path, mmap_mode="r") if path.endswith(".npy") else zarr.open_array(path, mode="r")


@lru_cache(None)
def open_h5(path):
    return h5py.File(path, "r") if os.path.exists(path) else None


class Volume:
    write_zarr = True

    def __init__(self):
        self.path = os.environ["NF_VOLUME"]
        image = open_image(self.path)
        assert image.ndim == 3 and image.dtype == np.uint8, f"{self.path}: {image.dtype} {image.shape}; needs uint8, 3D"
        self.shape, self.token = image.shape, os.environ.get("NF_TOKEN")
        self.voxel_size = tuple(float(v) for v in os.environ["NF_VOXEL_SIZE"].split(","))
        # {affinity: position in a tile} from where on its partner voxel is outside of the network input
        self.no_repulsion = {c: KEPT[np.argmax(o)].stop - max(o) for c, o in enumerate(model.offsets(self.voxel_size))}

    def read(self, lo, hi):
        index = [np.arange(a, b) % (2 * n - 2) for a, b, n in zip(lo, hi, self.shape)]
        index = [np.minimum(i, 2 * n - 2 - i) for i, n in zip(index, self.shape)]
        first = [i.min() for i in index]
        image = np.asarray(open_image(self.path)[box(first, [i.max() + 1 for i in index])])
        return image[np.ix_(*(i - a for i, a in zip(index, first)))]

    def check(self, step):
        if step == "predict":
            middle = self.read([n // 2 - 64 for n in self.shape], [n // 2 + 64 for n in self.shape])
            log(
                f"grey values in the middle: mean {middle.mean():.0f}, s.d. {middle.std():.0f}; "
                "training data: mean 120-155, s.d. 29-63"
            )

    def excluded(self, lo, hi):
        outside = np.ones([b - a for a, b in zip(lo, hi)], bool)
        outside[box((0, 0, 0), (max(n - a, 0) for n, a in zip(self.shape, lo)))] = False
        return outside


def overlap(lo, hi, lo2, hi2):
    s, e = [max(a, b) for a, b in zip(lo, lo2)], [min(a, b) for a, b in zip(hi, hi2)]
    return tuple(box((a - o for a, o in zip(s, start)), (b - o for b, o in zip(e, start))) for start in (lo, lo2))


class Segmentation:
    def __init__(self, volume):
        self.volume, self.out, self.voxel_size = volume, os.environ["NF_OUT"], volume.voxel_size
        self.offsets = model.offsets(volume.voxel_size)
        n_tiles = [-(-n // t) for n, t in zip(volume.shape, TILE)]
        self.padded = [n * t for n, t in zip(n_tiles, TILE)]
        self.tiles = [range(n) for n in n_tiles]
        if os.environ.get("NF_TILES"):
            z0, z1, y0, y1, x0, x1 = (int(v) for v in os.environ["NF_TILES"].split(","))
            self.tiles = [range(z0, z1), range(y0, y1), range(x0, x1)]
            if not all(0 <= r.start < r.stop <= n for r, n in zip(self.tiles, n_tiles)):
                sys.exit(f"NF_TILES={os.environ['NF_TILES']}: this volume has {n_tiles} tiles (z, y, x)")
        self.lo = [r.start * t for r, t in zip(self.tiles, TILE)]
        self.hi = [r.stop * t for r, t in zip(self.tiles, TILE)]
        self.cuts = [[self.borders(grid, axis) for axis in range(3)] for grid in range(3)]
        self.n_blocks = [[len(c) - 1 for c in cuts] for cuts in self.cuts]
        for folder in ("aff", "seg", "links", "claims"):
            os.makedirs(f"{self.out}/{folder}", exist_ok=True)

    def borders(self, grid, axis):
        n, size = self.padded[axis], BLOCK[axis]
        inner = [p for p in range(size - SHIFTS[grid][axis], n, size) if size // 2 <= p <= n - size // 2]
        return np.array([0, *inner, n])

    def claim(self, name):
        try:
            os.close(os.open(f"{self.out}/claims/{name}", os.O_CREAT | os.O_EXCL))
            return True
        except FileExistsError:
            return False

    def aff_file(self, z):
        return f"{self.out}/aff/aff_z{z:02d}.zarr"

    def read_strip(self, z, y):
        lo = [z * TILE[0] - MARGIN[0], y * TILE[1] - MARGIN[1], -MARGIN[2]]
        return self.volume.read(lo, (lo[0] + 128, lo[1] + 256, self.padded[2] + MARGIN[2]))

    def predict(self, gpu):
        import torch

        self.volume.check("predict")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        network = model.NeuronFlow(os.environ.get("NF_CKPT", "runs/multi_aff/ema.pt"), f"cuda:{gpu}")
        embedding = network.embed(self.volume.token, self.voxel_size)
        row_shape = (model.N_AFFINITIES, *TILE[:2], self.padded[2])
        reader, writer = ThreadPoolExecutor(1), ThreadPoolExecutor(1)
        for z in self.tiles[0]:
            if os.path.exists(self.aff_file(z)) or not self.claim(f"aff_{z:02d}"):
                continue
            t0, tmp = time.time(), self.aff_file(z) + ".tmp"
            aff = zarr.create_array(
                tmp,
                shape=(model.N_AFFINITIES, TILE[0], *self.padded[1:]),
                chunks=(model.N_AFFINITIES, *TILE),
                shards=row_shape,
                dtype=np.uint8,
                fill_value=0,
                overwrite=True,
            )
            strip, written = reader.submit(self.read_strip, z, self.tiles[1][0]), None
            for y in self.tiles[1]:
                image, strip = strip.result(), reader.submit(self.read_strip, z, y + 1)
                row = np.zeros(row_shape, np.uint8)
                for x in self.tiles[2]:
                    image_x = np.ascontiguousarray(image[:, :, x * TILE[2] : x * TILE[2] + 256])
                    if image_x[KEPT].any():
                        p = network.predict(image_x[None], embedding)[0][(slice(None), *KEPT)]
                        row[..., x * TILE[2] : (x + 1) * TILE[2]] = (p * 255).round().byte().cpu().numpy()
                if written:
                    written.result()
                written = writer.submit(aff.__setitem__, np.s_[:, :, y * TILE[1] : (y + 1) * TILE[1]], row)
            written.result()
            os.rename(tmp, self.aff_file(z))
            log(f"affinities of layer {z}: {time.time() - t0:.0f} s")

    def read_aff(self, lo, hi):
        out = np.zeros((model.N_AFFINITIES, *(b - a for a, b in zip(lo, hi))), np.uint8)
        for z in range(lo[0] // TILE[0], (hi[0] - 1) // TILE[0] + 1):
            if os.path.exists(self.aff_file(z)):
                here, there = overlap(lo, hi, (z * TILE[0], 0, 0), ((z + 1) * TILE[0], *self.padded[1:]))
                out[(slice(None), *here)] = open_image(self.aff_file(z))[(slice(None), *there)]
        return out

    def bounds(self, grid, block):
        lo, hi = zip(*(self.cuts[grid][i][b : b + 2].tolist() for i, b in enumerate(block)))
        return list(lo), list(hi)

    def blocks_in(self, grid, lo, hi):
        return list(
            itertools.product(
                *(
                    range(int(np.searchsorted(c, a, side="right")) - 1, int(np.searchsorted(c, b, side="left")))
                    for c, a, b in zip(self.cuts[grid], lo, hi)
                )
            )
        )

    def block_index(self, grid, block):
        return int(np.ravel_multi_index(block, self.n_blocks[grid]))

    def centrality(self, grid, lo, hi):
        distances = []
        for cuts, a, b, nm in zip(self.cuts[grid], lo, hi, self.voxel_size):
            p = np.arange(a, b)
            i = np.searchsorted(cuts, p, side="right")
            distances.append(np.minimum(p - cuts[i - 1], cuts[i] - 1 - p) * nm)
        z, y, x = distances
        return np.minimum(np.minimum(z[:, None, None], y[None, :, None]), x[None, None, :])

    def is_central(self, grid, lo, hi):
        return np.argmax([self.centrality(g, lo, hi) for g in range(3)], 0) == grid

    def seg_file(self, grid, z):
        return f"{self.out}/seg/seg_g{grid}_z{z:02d}.h5"

    def read_seg(self, grid, block):
        f, name = open_h5(self.seg_file(grid, block[0])), f"{block[1]}_{block[2]}"
        return f[name] if f is not None and name in f else None

    def segment_block(self, grid, block):
        lo, hi = self.bounds(grid, block)
        aff = self.read_aff(lo, hi)
        for c, first in self.volume.no_repulsion.items():
            axis = np.argmax(self.offsets[c])
            beyond = np.arange(lo[axis], hi[axis]) % TILE[axis] >= first
            np.moveaxis(aff[c], axis, 0)[beyond] = 255
        background = aff[:3].astype(np.float32).mean(0) < BACKGROUND * 255
        background |= self.volume.excluded(lo, hi)
        seg = np.zeros(background.shape, np.uint32)
        if not background.all():
            fits = [c for c, o in enumerate(self.offsets) if np.all(np.less(o, background.shape))]
            labels = mutex_watershed(
                aff[fits].astype(np.float64) / 255,
                [self.offsets[c] for c in fits],
                background,
                bias_long=float(os.environ.get("NF_BIAS_LONG", -0.85)),
                scale_long=SCALE_LONG,
            )
            labels = drop_small(labels, MIN_BLOCK_VOXELS)
            ids = np.unique(labels)
            seg = np.searchsorted(ids[ids > 0], labels, side="right").astype(np.uint32)
        central_voxels = np.bincount(seg[self.is_central(grid, lo, hi)], minlength=int(seg.max()) + 1)
        return zlib.compress(seg.tobytes(), 4), seg.shape, central_voxels

    def save_segments(self, path, tasks, results):
        with h5py.File(path, "w") as f:
            counts = []
            for (_, block), (data, shape, central_voxels) in zip(tasks, results):
                d = f.create_dataset(
                    f"{block[1]}_{block[2]}",
                    shape=shape,
                    dtype=np.uint32,
                    chunks=shape,
                    compression="gzip",
                    compression_opts=4,
                )
                d.id.write_direct_chunk((0, 0, 0), data)
                counts.append(central_voxels)
            f["block"] = np.array([self.block_index(*task) for task in tasks], np.int64)
            f["n_labels"] = np.array([len(c) for c in counts], np.int64)
            f["central_voxels"] = np.concatenate([np.zeros(0, np.int64), *counts])

    def link_block(self, grid, other, block):
        none = np.zeros((0, 2), np.int64)
        a = self.read_seg(grid, block)
        if a is None:
            return none
        lo, hi = self.bounds(grid, block)
        a = a[:].astype(np.int64)
        key_b, block_b = np.zeros_like(a), np.zeros_like(a)
        for block2 in self.blocks_in(other, lo, hi):
            seg = self.read_seg(other, block2)
            if seg is not None:
                here, there = overlap(lo, hi, *self.bounds(other, block2))
                part = seg[there].astype(np.int64)
                block_b[here] = self.block_index(other, block2)
                key_b[here] = np.where(part, (block_b[here] << 22) | part, 0)
        both = (a != 0) & (key_b != 0)
        if not both.any():
            return none
        keys, b = np.unique(key_b, return_inverse=True)
        blocks, block_b = np.unique(block_b, return_inverse=True)
        b, block_b = b.reshape(a.shape), block_b.reshape(a.shape)
        pairs, pair, shared = np.unique(a[both] * len(keys) + b[both], return_inverse=True, return_counts=True)
        id_a, id_b = pairs // len(keys), pairs % len(keys)
        voxels_a = np.bincount((a * len(blocks) + block_b)[a != 0])
        size_a = voxels_a[id_a * len(blocks) + np.searchsorted(blocks, keys[id_b] >> 22)]
        size_b = np.bincount(b[key_b != 0])[id_b]
        a_covered, b_covered = shared >= MIN_COVERAGE * size_a, shared >= MIN_COVERAGE * size_b
        central_a, central_b = (
            np.bincount(pair.ravel(), self.centrality(g, lo, hi)[both]) / shared for g in (grid, other)
        )
        same = (shared >= MIN_SHARED) & np.where(central_a >= central_b, b_covered, a_covered)
        return np.stack([(self.block_index(grid, block) << 22) | id_a[same], keys[id_b[same]]], 1)

    def save_links(self, path, tasks, results):
        np.save(path, np.concatenate(results))

    def layers(self):
        first, last = self.tiles[0][0], self.tiles[0][-1]
        for z in range(first, last + 2):
            for grid in range(3):
                if z < self.n_blocks[grid][0] and (grid > 0 or z <= last):
                    yield grid, z

    def units(self):
        layers = list(self.layers())
        blocks = {}
        for grid, z in layers:
            box_blocks = self.blocks_in(grid, [0, *self.lo[1:]], [1, *self.hi[1:]])
            blocks[grid, z] = [(z, y, x) for _, y, x in box_blocks]
            tiles_z = [z] if grid == 0 else [t for t in (z - 1, z) if t in self.tiles[0]]
            yield (
                f"g{grid}_{z:02d}",
                self.seg_file(grid, z),
                [self.aff_file(t) for t in tiles_z],
                self.segment_block,
                [(grid, b) for b in blocks[grid, z]],
                self.save_segments,
            )
        for grid, z in layers:
            for other in range(grid + 1, 3):
                z0, z1 = self.cuts[grid][0][z : z + 2]
                needed = [(other, b[0]) for b in self.blocks_in(other, (z0, 0, 0), (z1, 1, 1))]
                files = [self.seg_file(*layer) for layer in [(grid, z), *needed] if layer in layers]
                yield (
                    f"l{grid}{other}_{z:02d}",
                    f"{self.out}/links/{grid}{other}_{z:02d}.npy",
                    files,
                    self.link_block,
                    [(grid, other, b) for b in blocks[grid, z]],
                    self.save_links,
                )

    def missing(self):
        return [u for u in self.units() if not os.path.exists(u[1])]

    def work(self, processes):
        self.volume.check("work")
        last_message = 0
        while todo := self.missing():
            ready = (u for u in todo if all(os.path.exists(f) for f in u[2]) and self.claim(u[0]))
            unit = next(ready, None)
            if unit is None:
                if time.time() - last_message > 600:
                    last_message = time.time()
                    log(
                        "waiting for",
                        *(u[0] for u in todo),
                        "(claimed by other processes, or their inputs are missing)",
                    )
                time.sleep(5)
                continue
            (name, path, _, function, tasks, save), t0 = unit, time.time()
            tmp = os.path.join(os.path.dirname(path), "tmp_" + os.path.basename(path))
            with ProcessPoolExecutor(min(processes, len(tasks)), get_context("fork")) as pool:
                results = list(pool.map(function, *zip(*tasks)))
            save(tmp, tasks, results)
            os.rename(tmp, path)
            log(f"{name}: {len(tasks)} blocks, {time.time() - t0:.0f} s")

    def solve(self):
        if todo := self.missing():
            sys.exit("not finished, run `work` first: " + " ".join(u[0] for u in todo))
        n_labels = [np.zeros(np.prod(n), np.int64) for n in self.n_blocks]
        files = [(grid, open_h5(self.seg_file(grid, z))) for grid, z in sorted(self.layers())]
        for grid, f in files:
            n_labels[grid][f["block"][:]] = f["n_labels"][:]
        n_nodes = int(sum(n.sum() for n in n_labels))
        first = np.cumsum([0, *np.concatenate(n_labels)[:-1]])
        first = np.split(first, np.cumsum([len(n) for n in n_labels])[:-1])
        voxels = np.zeros(n_nodes)
        for grid, f in files:
            n = f["n_labels"][:]
            within = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
            voxels[np.repeat(first[grid][f["block"][:]], n) + within] = f["central_voxels"][:]

        links = []
        for path in glob.glob(f"{self.out}/links/[012]*.npy"):
            keys, grids = np.load(path), [int(g) for g in os.path.basename(path)[:2]]
            links.append([first[g][k >> 22] + (k & (1 << 22) - 1) for g, k in zip(grids, keys.T)])
        a, b = np.concatenate(links, 1)
        graph = coo_matrix((np.ones(len(a), bool), (a, b)), shape=(n_nodes, n_nodes))
        _, component = connected_components(graph, directed=False)
        keep = np.bincount(component, voxels)[component] >= MIN_VOXELS
        keep[np.concatenate([f[n > 0] for f, n in zip(first, n_labels)])] = False
        objects, index = np.unique(component[keep], return_inverse=True)
        lut = np.zeros(n_nodes, np.uint64)
        lut[keep] = index + 1
        np.save(f"{self.out}/lut.npy", lut)
        np.savez(f"{self.out}/lut_first.npz", *first)
        log(f"{n_nodes} segments, {len(a)} links, {len(objects)} objects of at least {MIN_VOXELS} voxels")

    def write_labels(self, lo, hi):
        lut, first = np.load(f"{self.out}/lut.npy", mmap_mode="r"), np.load(f"{self.out}/lut_first.npz")
        out = np.zeros([b - a for a, b in zip(lo, hi)], np.uint64)
        for grid in range(3):
            for block in self.blocks_in(grid, lo, hi):
                seg = self.read_seg(grid, block)
                if seg is not None:
                    here, there = overlap(lo, hi, *self.bounds(grid, block))
                    part = seg[there]
                    start, stop = [a + s.start for a, s in zip(lo, here)], [a + s.stop for a, s in zip(lo, here)]
                    m = self.is_central(grid, start, stop)
                    out[here][m] = lut[first[f"arr_{grid}"][self.block_index(grid, block)] + part[m].astype(np.int64)]
        if self.volume.write_zarr:
            zarr.open_array(f"{self.out}/labels.zarr", mode="r+")[box(lo, hi)] = out
        shape, voxel_size = self.volume.shape[::-1], self.voxel_size[::-1]
        return lo[::-1], write_region(f"{self.out}/ng", shape, voxel_size, lo[::-1], out.transpose(2, 1, 0))

    def write(self, processes):
        path, shape, voxel_size = f"{self.out}/ng", self.volume.shape[::-1], self.voxel_size[::-1]
        for level in range(len(LEVELS)):
            open_level(path, level, shape, voxel_size, create=True)
        if self.volume.write_zarr:
            zarr.create_array(
                f"{self.out}/labels.zarr",
                shape=self.volume.shape,
                chunks=(128, 128, 128),
                dtype=np.uint64,
                overwrite=True,
            )
        end = [min(n, b) for n, b in zip(self.volume.shape, self.hi)]
        corners = itertools.product(*(range(a // REGION * REGION, b, REGION) for a, b in zip(self.lo, end)))
        regions = [(lo, [min(a + REGION, n) for a, n in zip(lo, (end[0], *self.volume.shape[1:]))]) for lo in corners]
        # tensorstore does not survive a fork
        with ProcessPoolExecutor(processes, get_context("spawn"), max_tasks_per_child=4) as pool:
            write_coarse_levels(path, shape, voxel_size, list(pool.map(self.write_labels, *zip(*regions))))
        log(f"wrote {path}")


def main(volume_class, description):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("predict", "work", "solve", "write"))
    p.add_argument("n", type=int, nargs="?", help="predict: number of the GPU; work, write: processes")
    args = p.parse_args()
    if "NF_OUT" not in os.environ or (args.n is None) != (args.step == "solve"):
        p.error("set NF_OUT, and give a number for all steps but solve")
    segmentation = Segmentation(volume_class())
    getattr(segmentation, args.step)(*([] if args.n is None else [args.n]))


if __name__ == "__main__":
    main(Volume, __doc__)
