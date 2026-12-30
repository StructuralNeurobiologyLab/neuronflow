"""NERL of a segmentation (neuroglancer; folder or address) on a folder of skeletons, as in funlib.evaluate.

One networkx node-link JSON file per neuron, named by a number (1.json), with position (voxels; x, y, z) and radius_nm
of every node, and voxel_resolution (nm; x, y, z) of the graph; without radii: --rule two_skeletons.
"""

import argparse
import collections
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import edt
import fastremap
import numpy as np
import tensorstore as ts
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ZONE_NM, MIN_RUN_UM, STEP_NM = 2200.0, 1.0, 80.0
COARSE = 3


class Skeleton:
    def __init__(self, path, voxel_nm=None):
        graph = json.load(open(path))
        self.voxel_nm = np.array(voxel_nm or graph["graph"]["voxel_resolution"], float)
        index = {n["id"]: i for i, n in enumerate(graph["nodes"])}
        self.voxels = np.array([n["position"] for n in graph["nodes"]], np.int64)
        self.nm = self.voxels * self.voxel_nm
        self.radii = np.array([n.get("radius_nm", 0.0) for n in graph["nodes"]], float)
        self.links = np.array([(index[e["source"]], index[e["target"]]) for e in graph["links"]])
        self.edges = self.links[[not e.get("soma_edge") for e in graph["links"]]]
        self.lengths = np.linalg.norm(self.nm[self.edges[:, 0]] - self.nm[self.edges[:, 1]], axis=1) / 1000.0  # um

    def set_labels(self, labels):
        self.labels = labels
        a, b = labels[self.edges].T
        self.inside = (a == b) & (a > 0)

    def run_lengths(self, merged):
        runs = collections.defaultdict(float)
        for label, length in zip(self.labels[self.edges[self.inside, 0]].tolist(), self.lengths[self.inside]):
            if label not in merged:
                runs[label] += length
        return runs

    def longest_runs(self):
        n, (a, b) = len(self.nm), self.edges[self.inside].T
        _, piece = connected_components(coo_matrix((np.ones(len(a), bool), (a, b)), shape=(n, n)), directed=False)
        lengths, longest = np.bincount(piece[a], self.lengths[self.inside], minlength=n), collections.defaultdict(float)
        for i in np.unique(a):
            label = int(self.labels[i])
            longest[label] = max(longest[label], lengths[piece[i]])
        return longest

    def densified(self):
        points, radii = [self.nm], [self.radii]
        for a, b in self.links:
            k = int(np.linalg.norm(self.nm[b] - self.nm[a]) // STEP_NM)
            t = np.arange(1, k + 1) / (k + 1)
            points.append(self.nm[a] + t[:, None] * (self.nm[b] - self.nm[a]))
            radii.append(self.radii[a] + t * (self.radii[b] - self.radii[a]))
        return np.concatenate(points), np.concatenate(radii)


def load_skeletons(folder, voxel_nm=None):
    paths = sorted(glob.glob(f"{folder}/*.json"), key=lambda p: int(os.path.basename(p).split(".")[0]))
    return {os.path.basename(p): Skeleton(p, voxel_nm) for p in paths}


def shared_segments(skeletons):
    owners = collections.Counter()
    for sk in skeletons.values():
        owners.update(np.unique(sk.labels[sk.labels > 0]).tolist())
    return sorted(s for s, n in owners.items() if n > 1)


def run_length_scores(skeletons, merged):
    lengths = [float(sk.lengths.sum()) for sk in skeletons.values()]
    squares = [sum(v * v for v in sk.run_lengths(merged).values()) for sk in skeletons.values()]
    return lengths, squares, sum(squares) / sum(v * v for v in lengths)


def voxels_in_zone(points, radii, labels, res):
    centers = np.clip(np.round(points / res).astype(int), 0, np.array(coarse_seg.shape) - 1)
    margin = np.ceil((ZONE_NM + 200) / res).astype(int) + np.ceil(radii.max() / res).astype(int)
    lo = np.maximum(centers.min(0) - margin - 1, 0)
    hi = np.minimum(centers.max(0) + margin + 2, coarse_seg.shape)
    hull = np.zeros(hi - lo, bool)
    for center, radius in zip(centers - lo, radii):
        r = np.maximum(radius / res, 0.5)
        a = np.maximum(np.floor(center - r).astype(int), 0)
        b = np.minimum(np.ceil(center + r).astype(int) + 1, hull.shape)
        box = tuple(slice(i, j) for i, j in zip(a, b))
        distance2 = sum(((g - c) * d) ** 2 for g, c, d in zip(np.ogrid[box], center, res))
        hull[box] |= distance2 <= max(radius, 40.0) ** 2
    zone = edt.edt(~hull, anisotropy=tuple(res), black_border=False, parallel=4) <= ZONE_NM
    seg = coarse_seg[tuple(slice(i, j) for i, j in zip(lo, hi))][zone]
    return dict(zip(*(a.tolist() for a in np.unique(seg[np.isin(seg, labels)], return_counts=True))))


def hull_mergers(skeletons, volume, res, workers):
    global coarse_seg
    coarse_seg, new_ids = fastremap.renumber(np.asarray(volume.read().result()), in_place=True)
    coarse_seg = coarse_seg.astype(np.uint32, copy=False)
    sizes, mergers = np.bincount(coarse_seg.ravel()), {}
    segments = {
        name: {new_ids[s]: s for s, run in sk.longest_runs().items() if run >= MIN_RUN_UM and s in new_ids}
        for name, sk in skeletons.items()
    }
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        jobs = {
            name: pool.submit(voxels_in_zone, *sk.densified(), list(segments[name]), res)
            for name, sk in skeletons.items()
        }
        for name, job in jobs.items():
            inside = job.result()
            for i, segment in segments[name].items():
                outside = int(sizes[i]) - inside.get(i, 0)
                if outside:
                    mergers[segment] = dict(skeleton=name, outside_vx=outside)
    return mergers


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("segmentation")
    p.add_argument("skeletons")
    p.add_argument("out")
    p.add_argument(
        "--rule",
        choices=("hull", "two_skeletons"),
        default="hull",
        help="two_skeletons: counts only segments that hold two or more skeletons as merged",
    )
    p.add_argument("--voxel_size", help="nm; x,y,z; default: as in the skeleton files")
    p.add_argument("--workers", type=int, default=4, help="processes for the hull rule, about 12 GB of memory each")
    args = p.parse_args()
    skeletons = load_skeletons(args.skeletons, args.voxel_size and [float(v) for v in args.voxel_size.split(",")])
    voxel_nm = next(iter(skeletons.values())).voxel_nm
    url = args.segmentation if "://" in args.segmentation else f"file://{os.path.abspath(args.segmentation)}"

    def level(i):
        spec = {"driver": "neuroglancer_precomputed", "kvstore": f"{url}/", "scale_index": i}
        return ts.open(spec).result()[..., 0]

    volume = level(0)
    for sk in skeletons.values():
        inside = ((sk.voxels >= 0) & (sk.voxels < volume.shape)).all(1)
        labels = np.zeros(len(inside), np.uint64)
        labels[inside] = np.asarray(volume.vindex[tuple(sk.voxels[inside].T)].read().result())
        sk.set_labels(labels)
    multi_skeleton, by_hull = shared_segments(skeletons), {}
    if args.rule == "hull":
        assert all(sk.radii.any() for sk in skeletons.values()), "the hull rule needs skeletons with radii (curated)"
        by_hull = hull_mergers(skeletons, level(COARSE), voxel_nm * (8, 8, 4), args.workers)
    merged = {*multi_skeleton, *by_hull}

    lengths, squares, nerl = run_length_scores(skeletons, merged)
    per_skeleton = {}
    for (name, sk), length, square in zip(skeletons.items(), lengths, squares):
        per_skeleton[name] = dict(
            length_um=round(length, 1),
            erl_um=round(square / length, 2),
            nodes=len(sk.labels),
            nodes_bg=int((sk.labels == 0).sum()),
            merged_segments=[s for s in np.unique(sk.labels).tolist() if s in merged],
        )
    total = sum(lengths)
    erl, max_erl = sum(squares) / total, sum(v * v for v in lengths) / total
    result = dict(
        seg=args.segmentation,
        skeletons=args.skeletons,
        voxel_nm=voxel_nm.tolist(),
        merge_rule=args.rule,
        nerl=nerl,
        erl_um=erl,
        max_erl_um=max_erl,
        total_length_um=total,
        n_skeletons=len(skeletons),
        n_merged_segments=len(merged),
        hull_merges={str(s): v for s, v in by_hull.items()},
        multi_skeleton_merges=multi_skeleton,
        per_skeleton=per_skeleton,
    )
    json.dump(result, open(args.out, "w"), indent=1)
    print(f"NERL {nerl:.4f}  ERL {erl:.1f} um (max {max_erl:.1f})  mergers {len(merged)}  -> {args.out}")


if __name__ == "__main__":
    main()
