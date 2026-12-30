"""Mutex watershed of affinities, and sharded neuroglancer segmentation volumes with seven resolution levels."""

import os

import cc3d
import mwatershed
import numpy as np

# downsampling factors (x, y, z), chunk size, sharding (preshift, minishard and shard bits)
LEVELS = [
    ((1, 1, 1), (64, 64, 64), (6, 6, 11)),
    ((2, 2, 1), (64, 64, 128), (3, 6, 11)),
    ((4, 4, 2), (64, 64, 128), (2, 4, 11)),
    ((8, 8, 4), (64, 64, 64), (9, 6, 0)),
    ((16, 16, 8), (64, 64, 64), (6, 6, 0)),
    ((32, 32, 16), (64, 64, 64), (3, 6, 0)),
    ((64, 64, 32), (64, 64, 64), (0, 6, 0)),
]


def drop_small(seg, min_voxels):
    ids, counts = np.unique(seg, return_counts=True)
    seg[np.isin(seg, ids[counts < min_voxels])] = 0
    return seg


def mutex_watershed(aff, offsets, background, bias_short=-0.1, bias_long=-0.85, scale_long=1.0):
    a = aff.astype(np.float64)
    Z, Y, X = background.shape
    for c, (z, y, x) in enumerate(offsets[:3]):
        a[c][background] = 0
        a[c][: Z - z, : Y - y, : X - x][background[z:, y:, x:]] = 0
    a[:3] = np.clip(a[:3] + bias_short, 0, 1)
    a[3:] = np.clip(a[3:] + bias_long, -1, 0) * scale_long
    seg = mwatershed.agglom(affinities=a, offsets=[list(o) for o in offsets]) + 1
    seg[background] = 0
    return cc3d.connected_components(seg.astype(np.uint64), connectivity=6).astype(np.int64)


def open_level(path, level, shape, voxel_size, create=False):
    import tensorstore as ts

    factors, chunk, (preshift, minishard, shard) = LEVELS[level]
    size = [r * f for r, f in zip(voxel_size, factors)]
    sharding = {
        "@type": "neuroglancer_uint64_sharded_v1",
        "hash": "identity",
        "preshift_bits": preshift,
        "minishard_bits": minishard,
        "shard_bits": shard,
        "minishard_index_encoding": "gzip",
        "data_encoding": "gzip",
    }
    scale = {
        "size": [-(-n // f) for n, f in zip(shape, factors)],
        "resolution": size,
        "key": "_".join(map(str, size)),
        "encoding": "compressed_segmentation",
        "compressed_segmentation_block_size": [8, 8, 8],
        "chunk_size": list(chunk),
        "voxel_offset": [0, 0, 0],
        "sharding": sharding,
    }
    limits = {
        "cache_pool": {"total_bytes_limit": 0},
        "data_copy_concurrency": {"limit": 2},
        "file_io_concurrency": {"limit": 4},
    }
    return ts.open(
        {
            "driver": "neuroglancer_precomputed",
            "kvstore": {"driver": "file", "path": os.path.abspath(path)},
            "open": True,
            "create": create,
            "multiscale_metadata": {"type": "segmentation", "data_type": "uint64", "num_channels": 1},
            "scale_metadata": scale,
            "context": limits,
        }
    ).result()


def write_region(path, shape, voxel_size, origin, labels):
    for level in range(3):
        f = LEVELS[level][0]
        a = labels[:: f[0], :: f[1], :: f[2]].astype(np.uint64)
        box = tuple(slice(o // k, o // k + n) for o, k, n in zip(origin, f, a.shape))
        open_level(path, level, shape, voxel_size)[(*box, 0)].write(a).result()
    return labels[::8, ::8, ::4].copy()


def write_coarse_levels(path, shape, voxel_size, regions):
    level3 = np.zeros([-(-n // f) for n, f in zip(shape, LEVELS[3][0])], np.uint64)
    for origin, a in regions:
        level3[tuple(slice(o // f, o // f + n) for o, f, n in zip(origin, LEVELS[3][0], a.shape))] = a
    for level in range(3, len(LEVELS)):
        f = 2 ** (level - 3)
        a = level3[::f, ::f, ::f]
        volume = open_level(path, level, shape, voxel_size)
        volume[: a.shape[0], : a.shape[1], : a.shape[2], 0].write(a).result()
