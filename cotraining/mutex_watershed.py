"""Mutex watershed (Wolf et al., ECCV 2018) of float16 affinities; ties: attractive first, then by channel and voxel.

72 to 167 s and up to 11 GB per patch of 577^3 voxels with the biases of the paper; 380 s and 30 GB with --bl -1.4.
"""

import functools

import numba
import numpy as np


@functools.lru_cache
def edge_ranks(bias_short, bias_long):
    values = np.arange(65536, dtype=np.uint16).view(np.float16)
    with np.errstate(invalid="ignore"):
        values = np.clip(np.nan_to_num(values), np.float16(0), np.float16(1)).astype(np.float64)
    weights = np.stack([np.clip(values + bias_short, 0, 1), np.clip(values + bias_long, -1, 0)])
    order = np.stack([-np.abs(weights), weights <= 0], -1).reshape(-1, 2)
    ranks = np.unique(order, axis=0, return_inverse=True)[1].reshape(weights.shape)
    return np.where(weights != 0, ranks, -1).astype(np.int32)


@numba.njit(cache=True)
def sort_edges(aff, offsets, steps, ranks, n_ranks, foreground):
    n_channels, X, Y, Z = aff.shape
    ends, edges = np.zeros(n_ranks * n_channels + 1, np.int64), np.zeros(0, np.uint32)
    for fill in (False, True):
        if fill:
            ends = np.cumsum(ends)
            edges = np.zeros(ends[-1], np.uint32)
        for c in range(n_channels):
            table = ranks[int(c >= 3)]
            for x in range(X - offsets[c, 0]):
                for y in range(Y - offsets[c, 1]):
                    for z in range(Z - offsets[c, 2]):
                        r, v = table[aff[c, x, y, z]], (x * Y + y) * Z + z
                        if 0 <= r < n_ranks and (c < 3 or (foreground[v] and foreground[v + steps[c]])):
                            k = r * n_channels + c
                            if fill:
                                edges[ends[k]] = v
                                ends[k] += 1
                            else:
                                ends[k + 1] += 1
    return edges, ends


@numba.njit(cache=True)
def find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@numba.njit(cache=True)
def slot(table, key):
    last = len(table) - 1
    i = np.int64((key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(24)) & last
    while table[i] != 0 and table[i] != key:
        i = (i + 1) & last
    return i


@numba.njit(cache=True)
def pair(a, b):
    return (np.uint64(min(a, b)) << np.uint64(32)) | np.uint64(max(a, b))


@numba.njit(cache=True)
def partition(size, edges, ends, steps):
    parent = np.arange(size).astype(np.uint32)
    exclusive, n_exclusive = np.zeros(1 << 24, np.uint64), 0
    first, degree = np.zeros(size, np.uint32), np.zeros(size, np.uint32)
    other, following, n_entries = np.zeros(1 << 24, np.uint32), np.zeros(1 << 24, np.uint32), 1
    start = 0
    for k, end in enumerate(ends):
        c = k % len(steps)
        for v in edges[start:end]:
            a, b = find(parent, np.int64(v)), find(parent, v + steps[c])
            if a == b:
                continue
            i = slot(exclusive, pair(a, b))
            if exclusive[i] != 0:
                continue
            if c >= 3:
                exclusive[i] = pair(a, b)
                n_exclusive += 1
                if n_entries + 2 > len(other):
                    other, following = np.append(other, other), np.append(following, following)
                for x, y in ((a, b), (b, a)):
                    other[n_entries], following[n_entries], first[x] = y, first[x], n_entries
                    degree[x] += 1
                    n_entries += 1
            else:
                if degree[a] < degree[b]:
                    a, b = b, a
                parent[b] = a
                entry = first[b]
                while entry != 0:
                    after, x = following[entry], find(parent, other[entry])
                    i = slot(exclusive, pair(a, x))
                    if exclusive[i] == 0:
                        exclusive[i] = pair(a, x)
                        n_exclusive += 1
                        other[entry], following[entry], first[a] = x, first[a], entry
                        degree[a] += 1
                    entry = after
            if 4 * n_exclusive > 3 * len(exclusive):
                old, exclusive = exclusive, np.zeros(2 * len(exclusive), np.uint64)
                for key in old:
                    if key != 0:
                        exclusive[slot(exclusive, key)] = key
        start = end
    for v in range(size):
        parent[v] = find(parent, v)
    return parent


def mutex_watershed(aff, offsets, bias_short, bias_long):
    ranks, shape, offsets = edge_ranks(float(bias_short), float(bias_long)), aff.shape[1:], np.array(offsets)
    bits, foreground = np.ascontiguousarray(aff, np.float16).view(np.uint16), np.zeros(shape, bool)
    for a, (x, y, z) in zip(bits, offsets[:3]):
        inside = (slice(shape[0] - x), slice(shape[1] - y), slice(shape[2] - z))
        attractive = ranks[0][a[inside]] >= 0
        foreground[inside] |= attractive
        foreground[x:, y:, z:] |= attractive
    steps = offsets @ [shape[1] * shape[2], shape[2], 1]
    edges, ends = sort_edges(bits, offsets, steps, ranks, int(ranks[0].max()) + 1, foreground.ravel())
    roots = partition(foreground.size, edges, ends[:-1], steps)
    return np.where(foreground, roots.reshape(shape) + 1, 0).astype(np.uint32)
