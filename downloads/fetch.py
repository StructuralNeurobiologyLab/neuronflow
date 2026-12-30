"""Downloads the public images and labels.

box SOURCE SPLIT OUT   training or validation box of h01, j0126, microns, hemibrain or liconn: OUT/SOURCE_SPLIT
check OUT              compares these boxes with those of the paper
cubes, j0256_cubes     images of j0126 and j0256 as Knossos cubes for NeuronFlow
zarr, tissue, mask     images (x, y, z), tissue classification and tissue mask of j0126
A repeated call of box, cubes or j0256_cubes resumes.
"""

import argparse
import hashlib
import itertools
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import tensorstore as ts
import zarr
from scipy.ndimage import zoom
from tqdm import tqdm

H01 = "https://storage.googleapis.com/h01-release/data/20210601/"
J0126 = "https://storage.googleapis.com/j0126-nature-methods-data/GgwKmcKgrcoNxJccKuGIzRnQqfit9hnfK1ctZzNbnuU/"
J0256 = "https://s3.nexus.mpcdf.mpg.de/nisb-ng/ng/"
MICRONS = "https://storage.googleapis.com/iarpa_microns/minnie/minnie65/"
HEMI = "https://storage.googleapis.com/neuroglancer-janelia-flyem-hemibrain/"
LICONN = "https://storage.googleapis.com/liconn-public/ExPID82_1/"
# origins of the boxes and their size in voxels (x, y, z); layers: volume, mip level, upsampling
SOURCES = {
    "h01": dict(
        train=(250000, 170000, 1000),
        val=(258192, 170000, 1000),
        shape=(4096, 4096, 4096),
        layers=dict(img=(H01 + "4nm_raw", 1, 1), seg=(H01 + "c3", 0, 1)),
    ),
    "j0126": dict(
        train=(1984, 1408, 64),
        val=(448, 5760, 0),
        shape=(4096, 4096, 4096),
        layers=dict(img=(J0126 + "rawdata_realigned", 0, 1), seg=(J0126 + "ffn_segmentation", 0, 1)),
    ),
    "microns": dict(
        train=(98624, 88832, 22080),
        val=(142272, 127296, 17408),
        shape=(4096, 4096, 4096),
        layers=dict(img=(MICRONS + "em", 0, 1), seg=(MICRONS + "seg", 0, 1), syn=(MICRONS + "clefts", 0, 1)),
    ),
    "hemibrain": dict(
        train=(11584, 15552, 25536),
        val=(18624, 25856, 17408),
        shape=(4096, 4096, 4096),
        layers=dict(
            img=(HEMI + "emdata/raw/jpeg", 0, 1),
            seg=(HEMI + "v1.2/segmentation", 0, 1),
            mito=(HEMI + "v1.2/mito-objects", 0, 1),
        ),
    ),
    "liconn": dict(
        train=(960, 1024, 0),
        val=(1088, 5376, 0),
        shape=(4096, 4096, 1536),
        layers=dict(img=(LICONN + "image_230130b", 0, 1), seg=(LICONN + "segmentation/231030_agg_240123", 0, 2)),
    ),
}
# of the central 128^3 voxels of the boxes that the paper used
SHA256 = {
    "h01_train/img": "c665a55f2abfab95",
    "h01_train/seg": "835325929287ab5f",
    "h01_val/img": "0b4e3abf6aabb62c",
    "h01_val/seg": "28b83ea076dccb51",
    "microns_train/img": "cae2dda0815552a1",
    "microns_train/seg": "94b81438893249fd",
    "microns_val/img": "fe427d3361edd218",
    "microns_val/seg": "f60db1d69e9a38d2",
    "hemibrain_train/img": "8a6f387d06f97eed",
    "hemibrain_train/seg": "ffae7ae240e43b19",
    "hemibrain_val/img": "17e33c3517020910",
    "hemibrain_val/seg": "d5254b3d994ec1f0",
    "j0126_train/img": "cfdfa62345071b65",
    "j0126_train/seg": "c5332e6d2a978ecd",
    "j0126_val/img": "d7d439ae41acadd0",
    "j0126_val/seg": "c1d8704a145fdcd1",
    "liconn_train/img": "f291d66dc3a5c6a7",
    "liconn_train/seg": "d2e9386971222cd8",
    "liconn_val/img": "d313b7c8bb5cc5e1",
    "liconn_val/seg": "d424ad128268d32d",
}
CUBE = 128


def layer(url, scale=0):
    return ts.open(
        {"driver": "neuroglancer_precomputed", "scale_index": scale, "kvstore": url + "/"}, read=True
    ).result()


def for_all_blocks(work, shape, size, threads=16):
    corners = list(itertools.product(*(range(0, n, size) for n in shape)))
    with ThreadPoolExecutor(threads) as pool:
        for _ in tqdm(pool.map(work, corners), total=len(corners)):
            pass


def region(corner, size, shape):
    return tuple(slice(c, min(c + size, n)) for c, n in zip(corner, shape))


def box(source, split, out):
    origin, shape = SOURCES[source][split], SOURCES[source]["shape"]
    folder = f"{out}/{source}_{split}"
    os.makedirs(folder, exist_ok=True)
    for name, (url, scale, up) in SOURCES[source]["layers"].items():
        volume = layer(url, scale)
        if name == "img":
            resolution = [float(d.multiplier) for d in volume.dimension_units[:3]]
            json.dump({"shape": shape, "resolution_nm": resolution}, open(f"{folder}/meta.json", "w"))
        dtype = volume.dtype.numpy_dtype
        store = zarr.open_array(f"{folder}/{name}.zarr", mode="a", shape=shape, dtype=dtype, chunks=(256,) * 3)
        done_file = f"{folder}/.{name}.done"
        done = set(open(done_file).read().splitlines()) if os.path.exists(done_file) else set()

        def work(corner):
            if str(corner) in done:
                return
            block = region(corner, 512, shape)
            part = tuple(slice((o + s.start) // up, (o + s.stop) // up) for o, s in zip(origin, block))
            data = np.asarray(volume[(*part, 0)].read().result())
            store[block] = data.repeat(up, 0).repeat(up, 1).repeat(up, 2)
            with open(done_file, "a") as f:
                f.write(f"{corner}\n")

        for_all_blocks(work, shape, 512, threads=4)


def check(out):
    """compares the downloaded boxes with those of the paper"""
    bad = 0
    for name, expected in SHA256.items():
        result = "missing"
        if os.path.exists(f"{out}/{name}.zarr"):
            a = zarr.open(f"{out}/{name}.zarr", mode="r")
            centre = np.ascontiguousarray(a[tuple(slice(n // 2 - 64, n // 2 + 64) for n in a.shape[:3])])
            result = "ok" if hashlib.sha256(centre.tobytes()).hexdigest()[:16] == expected else "DIFFERENT"
        bad += result != "ok"
        print(f"{name:22s} {result}")
    sys.exit(bad > 0)


def write_cube(root, prefix, mag, corner, block):
    x, y, z = (c // CUBE for c in corner)
    folder = f"{root}/mag{mag}/x{x:04d}/y{y:04d}/z{z:04d}"
    os.makedirs(folder, exist_ok=True)
    path = f"{folder}/{prefix}_mag{mag}_x{x:04d}_y{y:04d}_z{z:04d}.raw"
    block.transpose(2, 1, 0).tofile(path + ".tmp")
    os.replace(path + ".tmp", path)


def cubes(raw, prefix, out):
    full = raw.shape[:3]

    def work(corner):
        x, y, z = (c // (2 * CUBE) for c in corner)
        if os.path.exists(f"{out}/mag2/x{x:04d}/y{y:04d}/z{z:04d}/{prefix}_mag2_x{x:04d}_y{y:04d}_z{z:04d}.raw"):
            return
        block = np.zeros((2 * CUBE,) * 3, np.uint8)
        hi = [min(c + 2 * CUBE, s) for c, s in zip(corner, full)]
        data = np.asarray(raw[corner[0] : hi[0], corner[1] : hi[1], corner[2] : hi[2], 0].read().result())
        block[: data.shape[0], : data.shape[1], : data.shape[2]] = data
        for d in itertools.product((0, CUBE), repeat=3):
            if all(c + o < s for c, o, s in zip(corner, d, full)):
                part = block[tuple(slice(o, o + CUBE) for o in d)]
                write_cube(out, prefix, 1, [c + o for c, o in zip(corner, d)], part)
        # not the mean: identical to the cubes used for the paper
        write_cube(out, prefix, 2, [c // 2 for c in corner], zoom(block, 0.5, order=1))

    for_all_blocks(work, full, 2 * CUBE)


def to_zarr(name, out):
    src = layer(J0126 + name)
    shape = src.shape[:3]
    dst = zarr.open_array(out, mode="a", shape=shape, chunks=(256,) * 3, dtype="uint8", fill_value=0)

    def work(corner):
        s = region(corner, 256, shape)
        dst[s] = np.asarray(src[s + (0,)].read().result())

    for_all_blocks(work, shape, 256)


def tissue(out):
    src = layer(J0126 + "tissue_classification", scale=1)
    shape = src.shape[:3]
    channels = {"vessel": 1, "myelin": 3}
    with h5py.File(out, "w") as f:
        for name in channels:
            f.create_dataset(
                name, shape=shape[::-1], dtype=np.uint8, chunks=(16, 128, 128), compression="gzip", compression_opts=1
            )

        def work(corner):
            s = region(corner, 256, shape)
            data = np.asarray(src[s].read().result())
            for name, c in channels.items():
                f[name][s[::-1]] = data[..., c].transpose(2, 1, 0)

        for_all_blocks(work, shape, 256, threads=1)


if __name__ == "__main__":
    commands = {
        "box": box,
        "check": check,
        "cubes": lambda out: cubes(layer(J0126 + "rawdata_realigned"), "j0126_realigned", out),
        "j0256_cubes": lambda out: cubes(layer(J0256 + "j0256_em"), "j0256", out),
        "zarr": lambda out: to_zarr("rawdata_realigned", out),
        "mask": lambda out: to_zarr("tissue_mask", out),
        "tissue": tissue,
    }
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=commands)
    p.add_argument("args", nargs="+", metavar="SOURCE SPLIT OUT")
    a = p.parse_args()
    commands[a.command](*a.args)
