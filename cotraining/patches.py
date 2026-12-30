"""Segmentation of the j0126 volume (x, y, z) in patches that share one layer of voxels, and NERL at the skeletons."""

import os
import sys

import cc3d
import numpy as np
from skimage.metrics import variation_of_information

from neuronflow.score import load_skeletons, run_length_scores, shared_segments

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [os.path.join(HERE, "banis"), os.path.join(HERE, "banis", "j0126")]
from segment import flood_fill_6 as connected_components  # noqa: E402,F401
from segment import patch_grid, seam_pairs  # noqa: E402

PATCH, MIN_OVERLAP, CONTEXT = 512, 0.9, 32
SKELETONS = os.environ.get("NF_SKELETONS_ORIGINAL", os.path.join(HERE, "..", "zebra_finch", "skeletons", "original"))
SIDES = {
    "lo0": np.s_[:1],
    "lo1": np.s_[:, :1],
    "lo2": np.s_[:, :, :1],
    "hi0": np.s_[-1:],
    "hi1": np.s_[:, -1:],
    "hi2": np.s_[:, :, -1:],
}


def grid_of(shape):
    return patch_grid(shape, PATCH)[0]


def mutex_watershed_patch(aff, box, bias_short, bias_long, mask=None):
    from cotraining.mutex_watershed import mutex_watershed

    x, y, z = aff.attrs["long_range"]
    offsets = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [x, 0, 0], [0, y, 0], [0, 0, z]]
    lo = [a - 1 - CONTEXT for a, _ in box]
    region = [slice(max(a, 0), min(b + CONTEXT, n)) for a, (_, b), n in zip(lo, box, aff.shape[1:])]
    inside = tuple(slice(r.start - a, r.stop - a) for r, a in zip(region, lo))
    padded = np.zeros((6, *[PATCH + 1 + 2 * CONTEXT] * 3), np.float16)
    padded[(slice(None), *inside)] = np.clip(np.nan_to_num(aff[(slice(None), *region)]), 0.0, 1.0)
    if mask is not None:
        half = tuple(slice(r.start // f, (r.stop - 1) // f + 1) for r, f in zip(region, (2, 2, 1)))
        fine = (
            np.asarray(mask[half]).astype(bool).repeat(2, 0).repeat(2, 1)[region[0].start % 2 :, region[1].start % 2 :]
        )
        fine = fine[: region[0].stop - region[0].start, : region[1].stop - region[1].start]
        excluded = np.zeros(padded.shape[1:], bool)
        excluded[inside][: fine.shape[0], : fine.shape[1], : fine.shape[2]] = fine
        for c, (x, y, z) in enumerate(offsets):
            X, Y, Z = excluded.shape
            padded[c][excluded] = 0
            padded[c][: X - x, : Y - y, : Z - z][excluded[x:, y:, z:]] = 0
    seg = cc3d.dust(mutex_watershed(padded, offsets, bias_short, bias_long), threshold=2, connectivity=6)
    seg = cc3d.connected_components(seg, connectivity=6).astype(np.uint32)
    return np.ascontiguousarray(seg[(slice(CONTEXT, -CONTEXT),) * 3])


def interior(seg, box):
    return seg[tuple(slice(1, 1 + b - a) for a, b in box)]


def describe(seg, box, nodes):
    counts = np.bincount(interior(seg, box).ravel())
    ids = np.nonzero(counts)[0]
    ids = ids[ids > 0].astype(np.uint32)
    x, y, z = (nodes - [a - 1 for a, _ in box]).T
    faces = {k: seg[s].copy() for k, s in SIDES.items()}
    return dict(n=int(seg.max()), ids=ids, counts=counts[ids], nodes=seg[x, y, z], faces=faces)


def match_faces(patches, pool, filtered=True):
    jobs = []
    for p in sorted(patches):
        for axis in range(3):
            q = tuple(v + (i == axis) for i, v in enumerate(p))
            low, high = patches[p]["faces"].get(f"hi{axis}"), patches.get(q, {}).get("faces", {}).get(f"lo{axis}")
            if low is not None and high is not None:
                jobs.append((p, q, pool.submit(seam_pairs, low, high, MIN_OVERLAP, filtered)))
    return [(p, q, job.result()) for p, q, job in jobs]


def stitch(patches, pairs, min_voxels):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as graph_components

    order = sorted(patches)
    offset = dict(zip(order, np.cumsum([0] + [patches[p]["n"] + 1 for p in order]).tolist()))
    links = [(offset[p] + a, offset[q] + b) for p, q, labels in pairs for a, b in labels]
    joined, links = np.unique(np.array(links, np.int64), return_inverse=True)
    a, b = links.reshape(-1, 2).T
    graph = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(len(joined),) * 2)
    n, component = graph_components(graph, directed=False)
    joined, component = np.append(joined, -1), np.append(component, -1)
    position, sizes = {}, np.zeros(n + 1, np.int64)
    for p in order:
        ids = offset[p] + patches[p]["ids"].astype(np.int64)
        i = np.searchsorted(joined[:-1], ids)
        position[p] = np.where(joined[i] == ids, component[i], -1)
        np.add.at(sizes, position[p], patches[p]["counts"])
    keep = sizes > min_voxels
    keep[-1] = False
    new, total, out = np.where(keep, np.cumsum(keep), 0), int(keep.sum()), {}
    for p in order:
        single = (position[p] < 0) & (patches[p]["counts"] > min_voxels)
        out[p] = new[position[p]]
        out[p][single] = total + np.arange(1, single.sum() + 1)
        total += int(single.sum())
    return out, total


class Nodes:
    def __init__(self, shape):
        self.skeletons = {split: load_skeletons(f"{SKELETONS}/{split}", (9, 9, 20)) for split in ("val", "test")}
        voxels = [sk.voxels for skeletons in self.skeletons.values() for sk in skeletons.values()]
        self.positions, index = np.unique(np.concatenate(voxels), axis=0, return_inverse=True)
        self.index = dict(
            zip(
                [(split, name) for split in self.skeletons for name in self.skeletons[split]],
                np.split(index.ravel(), np.cumsum([len(v) for v in voxels])[:-1]),
            )
        )
        self.by_patch = {}
        for i in np.nonzero(((self.positions >= 0) & (self.positions < shape)).all(1))[0]:
            self.by_patch.setdefault(tuple((self.positions[i] // PATCH).tolist()), []).append(i)

    def of(self, patch):
        return self.positions[self.by_patch.get(patch, [])]

    def labels(self, patches, new_labels):
        out = np.zeros(len(self.positions), np.int64)
        for p, index in self.by_patch.items():
            table = np.zeros(patches[p]["n"] + 1, np.int64)
            table[patches[p]["ids"]] = new_labels[p]
            out[index] = table[patches[p]["nodes"]]
        return out

    def score(self, labels, split):
        skeletons = self.skeletons[split]
        for name, sk in skeletons.items():
            sk.set_labels(labels[self.index[split, name]])
        merged, truth = (
            shared_segments(skeletons),
            np.repeat(np.arange(len(skeletons)), [len(sk.labels) for sk in skeletons.values()]),
        )
        seg = np.concatenate([sk.labels for sk in skeletons.values()])
        seg[seg == 0] = seg.max() + 1 + np.arange((seg == 0).sum())  # every node in the background is its own segment
        split, merge = variation_of_information(truth, seg).tolist()
        nerl = run_length_scores(skeletons, merged)[2]
        return dict(nerl=nerl, n_merge=len(merged), voi_split=split, voi_merge=merge)
