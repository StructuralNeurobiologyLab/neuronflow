"""Procedural segmentation of a NISB cube: neuron-like instances grow, fill the volume and get extracellular space."""

import argparse
import functools
import os
import pickle
import random

import cc3d
import networkx as nx
import numpy as np
import zarr
from scipy.ndimage import binary_closing, binary_dilation, binary_opening
from scipy.spatial import KDTree
from skimage.morphology import ball as sk_ball
from tqdm import tqdm

MARGIN, MAX_BRANCHES = 32, 20
SOMA_RADIUS = 200, 250
SETTINGS = {
    "base": dict(radius=(1, 25), gap=1, fill=True, erode=0, z_voxel=20),
    "touching_thin": dict(radius=(1, 8), gap=1, fill=True, erode=0, z_voxel=20),
    "no_touch_thick": dict(radius=(8, 25), gap=5, fill=False, erode=0, z_voxel=20),
    "liconn": dict(radius=(1, 25), gap=1, fill=True, erode=1, z_voxel=12),
}


@functools.lru_cache(None)
def ball(radius):
    return sk_ball(radius).astype(bool)


class Branch:
    def __init__(self, label, position, radius, budget):
        self.label, self.position, self.radius, self.budget = label, position, radius, budget
        self.momentum = np.zeros(3)

    def place_sphere(self, canvas, gap):
        noise = np.random.randn(3)
        noise /= np.linalg.norm(noise)
        direction = self.momentum * 0.25 + noise * (1 - 0.25)
        axis = np.abs(direction).argmax()
        step = np.zeros(3, int)
        step[axis] = 1 if direction[axis] > 0 else -1
        position, limit = self.position + step, self.radius + MARGIN
        if (position < limit).any() or (position >= len(canvas) - limit).any():
            return False
        around = canvas[tuple(slice(p - self.radius, p + self.radius + 1) for p in position)][ball(self.radius)]
        if ((around != 0) & (around != self.label)).any():
            return False
        radius = self.radius - gap
        canvas[tuple(slice(p - radius, p + radius + 1) for p in position)][ball(radius)] = self.label
        self.momentum = self.momentum * 0.98 + step * (1 - 0.98)
        self.momentum /= np.linalg.norm(self.momentum) + 1e-8
        self.position = position
        return True


def grow(size, n_neurons, n_steps, radius, gap):
    r_min, r_max = radius[0] + gap, radius[1] + gap
    branches, somata = [], []

    def new_branch(parent, budget):
        branches.append(Branch(parent.label, parent.position, (r_min + r_max) // 2, budget))

    for label in range(1, n_neurons + 1):
        soma = Branch(label, np.random.randint(0, size, (3,)), random.randint(*SOMA_RADIUS), 0)
        n = random.randint(1, 3)
        soma.budget = MAX_BRANCHES // (n + 1)
        somata.append(soma)
        for _ in range(n):
            new_branch(soma, soma.budget)
    branches += somata

    canvas = np.zeros((size,) * 3, np.uint16)
    for _ in tqdm(range(n_steps)):
        for branch in branches:
            if branch.place_sphere(canvas, gap) and random.random() < 0.002 and branch.budget > 0:
                new_branch(branch, branch.budget // 2)
                branch.budget //= 2
            if random.random() < 0.01 or branch.radius > r_max:
                branch.radius = max(r_min, min(r_max, branch.radius + random.randint(-1, 1)))
    return canvas


def differs_from_next(seg, both_sides):
    out = np.zeros(seg.shape, bool)
    for axis in range(3):
        s, o = np.moveaxis(seg, axis, 0), np.moveaxis(out, axis, 0)
        change = s[:-1] != s[1:]
        o[:-1] |= change
        if both_sides:
            o[1:] |= change
    return out


def fill_nearest(canvas, workers):
    surface = (canvas != 0) & differs_from_next(canvas, both_sides=True)
    tree, labels = KDTree(np.argwhere(surface)[:, [1, 0, 2]], leafsize=1000), canvas[surface]
    seg = canvas.copy()
    for x, plane in enumerate(tqdm(seg)):
        empty = np.argwhere(plane == 0)
        points = np.stack([empty[:, 0], np.full(len(empty), x), empty[:, 1]], 1)
        plane[plane == 0] = labels[tree.query(points, workers=workers)[1]]
    return seg


def add_extracellular_space(seg, canvas, n_neurons, erode):
    inner = (slice(MARGIN, -MARGIN),) * 3
    border = np.ones(seg.shape, bool)
    border[inner] = False
    seg[border] = 0
    size = np.bincount(seg.ravel())
    present = np.flatnonzero(size)
    smallest = present[size[present].argsort()][: int(n_neurons * 0.1)]
    seg[np.isin(seg, smallest)] = 0
    grown = binary_dilation((canvas != 0) & ~np.isin(canvas, smallest), ball(1))
    space = (seg == 0) | differs_from_next(seg, both_sides=False)
    if erode:
        space = binary_dilation(space, ball(erode))
    blobs = np.stack([np.random.rand(*plane.shape) < 0.0001 for plane in seg])
    space |= binary_dilation(blobs, ball(3))
    space[grown] = False
    space = binary_closing(binary_dilation(space, ball(1)), ball(5))
    space[grown] = False
    space = binary_opening(space, ball(1))
    seg[cc3d.dust(space.astype(np.uint8), 1096, connectivity=6) > 0] = 0
    return cc3d.dust(seg, 4096, connectivity=6)


def downsample(seg, factor):
    seg = cc3d.connected_components(seg, connectivity=6)
    seg = seg[:, :, np.floor(np.arange(int(seg.shape[2] * factor)) / factor).astype(int)]
    return cc3d.connected_components(cc3d.dust(seg, 1024, connectivity=6), connectivity=6)


def skeletonize(seg, voxel_size, folder, workers):
    import igneous.task_creation as tc
    from cloudvolume import CloudVolume
    from taskqueue import LocalTaskQueue

    path = f"file://{os.path.abspath(folder)}"
    info = CloudVolume.create_new_info(
        1,
        "segmentation",
        "uint64",
        "compressed_segmentation",
        voxel_size,
        (0, 0, 0),
        seg.shape,
        chunk_size=(512, 512, 512),
    )
    volume = CloudVolume(path, info=info, bounded=False, fill_missing=True, non_aligned_writes=True)
    volume.commit_info()
    for x in tqdm(range(0, seg.shape[0], 512)):
        volume[x : min(x + 512, seg.shape[0])] = seg[x : x + 512].astype(np.uint64)
    teasar = dict(
        scale=2,
        const=400,
        pdrf_exponent=4,
        pdrf_scale=100000,
        soma_detection_threshold=1000,
        soma_acceptance_threshold=3000,
        soma_invalidation_scale=1.0,
        soma_invalidation_const=2000,
        max_paths=100,
    )
    with LocalTaskQueue(parallel=workers) as queue:
        queue.insert_all(
            tc.create_skeletonizing_tasks(
                path,
                mip=0,
                shape=(512, 512, 512),
                teasar_params=teasar,
                dust_threshold=100,
                fill_missing=True,
                spatial_index=True,
            )
        )
        queue.insert_all(tc.create_unsharded_skeleton_merge_tasks(path, dust_threshold=100, tick_threshold=200))
    volume = CloudVolume(path)
    files = os.listdir(f"{folder}/{volume.info['skeletons']}")
    graphs = []
    for label in sorted(int(f[:-3]) for f in files if f.endswith(".gz") and f[:-3].isdigit()):
        skeleton = volume.skeleton.get(label).downsample(10)
        graphs.append(inner_graph(skeleton, label, seg, np.array(voxel_size)))
    return nx.disjoint_union_all(graphs)


def inner_graph(skeleton, label, seg, voxel_size):
    graph = nx.empty_graph()
    for i, v in enumerate(skeleton.vertices):
        graph.add_node(i, nm_position=v, index_position=(v / voxel_size).astype(int), id=label)
    graph.add_edges_from(skeleton.edges.tolist())
    for node in list(graph):
        p = graph.nodes[node]["index_position"]
        if (seg[tuple(slice(max(0, i - 1), i + 1) for i in p)] != label).any():
            neighbours = list(graph.neighbors(node))
            graph.remove_node(node)
            graph.add_edges_from((neighbours[0], n) for n in neighbours[1:])
    return graph


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("out", help="folder of the cube, e.g. NISB/base/train/seed0")
    p.add_argument("--setting", choices=SETTINGS, default="base")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=3000, help="voxels of 9 nm along each side")
    p.add_argument("--neurons", type=int, default=500)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    s = SETTINGS[args.setting]
    random.seed(args.seed)
    np.random.seed(args.seed)
    seg = canvas = grow(args.size, args.neurons, args.steps, s["radius"], s["gap"])
    if s["fill"]:
        if args.setting == "liconn":
            np.random.seed(args.seed)  # as in the released cubes, for which the run was restarted here
        seg = add_extracellular_space(fill_nearest(canvas, args.workers), canvas, args.neurons, s["erode"])
    seg = downsample(seg, 9 / s["z_voxel"])
    os.makedirs(args.out, exist_ok=True)
    group = zarr.open_group(f"{args.out}/data.zarr", mode="w", zarr_format=2)
    group.create_array("seg", shape=seg.shape, dtype=np.uint16, chunks=(256, 256, 256))[:] = seg.astype(np.uint16)
    skeletons = skeletonize(seg, (9, 9, s["z_voxel"]), f"{args.out}/skeletonization", args.workers)
    pickle.dump(skeletons, open(f"{args.out}/skeleton.pkl", "wb"))
