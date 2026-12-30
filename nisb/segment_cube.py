"""Segments a NISB cube with NeuronFlow or BANIS-L*, both trained on NISB (Fig. 2c). BANIS has to be on the PYTHONPATH.

predict: affinities, averaged over the four rotations in the plane. NeuronFlow: 22 tasks; BANIS-L*: 16 tasks
segment: connected components, growth into the background, agglomeration; about 200 GB of memory
"""

import argparse
import collections
import heapq
import pickle

import numba
import numpy as np
import torch
import zarr
from tqdm import tqdm

SHORT = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
# long-range edges (z, y, x), thresholds of the components and of the growth, weight of the long range, last merge
SETTINGS = {
    "neuronflow": ([(0, 0, 9), (0, 0, 27), (0, 9, 0), (0, 27, 0), (6, 0, 0)], 0.995, 0.99, 2.0, 0.5),
    "banis": ([(0, 0, 10), (0, 10, 0), (10, 0, 0)], 0.72, 0.7, 1.0, 0.3),
}


def rotation_average(predict, image, offsets, a, b):
    """predict: images to affinities (channel, 3 axes) for these offsets; a, b: the axes of the plane"""
    total = count = 0
    for k in range(4):
        aff = torch.rot90(predict(torch.rot90(image, k, (a - 3, b - 3))), -k, (a - 3, b - 3))
        if k == 0:
            total, count = torch.zeros_like(aff), torch.zeros_like(aff)
        for c, offset in enumerate(offsets):
            offset = list(offset)
            for _ in range(k):
                offset[a], offset[b] = offset[b], -offset[a]
            reverse = tuple(-o for o in offset)
            shift = reverse if reverse in offsets else (0, 0, 0)  # an edge is stored at its lower voxel
            i = offsets.index(reverse if reverse in offsets else tuple(offset))
            here = (i, *(slice(n - s) for n, s in zip(aff.shape[1:], shift)))
            total[here] += aff[(c, *(slice(s, None) for s in shift))]
            count[here] += 1
    return total / count


def neuronflow_slab(image, task, path):
    from neuronflow.model import NeuronFlow, offsets

    network, (X, Y, Z) = NeuronFlow(path), image.shape[:3]
    embedding, all_offsets = network.embed("j0126", (20, 9, 9)), offsets((20, 9, 9))
    channels = [all_offsets.index(o) for o in SHORT + SETTINGS["neuronflow"][0]]
    z0, z1 = 64 * task, min(Z, 64 * task + 64)
    first = min(max(z0 - 32, 0), Z - 128)
    image = np.ascontiguousarray(image[:, :, first : first + 128, 0].transpose(2, 1, 0))
    ramp = torch.minimum(torch.arange(256) + 1, 256 - torch.arange(256)).float()
    weight, total, weights = ramp[:, None] * ramp, torch.zeros(len(channels), z1 - z0, Y, X), torch.zeros(Y, X)

    def predict(x):
        return network.predict(x.contiguous().numpy()[None], embedding)[0]

    for y in tqdm([*range(0, Y - 256, 128), Y - 256]):
        for x in [*range(0, X - 256, 128), X - 256]:
            box = np.s_[y : y + 256, x : x + 256]
            aff = rotation_average(predict, torch.from_numpy(image[(slice(None), *box)]), all_offsets, 1, 2)
            total[(..., *box)] += aff[channels, z0 - first : z1 - first].cpu() * weight
            weights[box] += weight
    return (slice(z0, z1), slice(0, Y), slice(0, X)), (total / weights).numpy()


class RotationAverage(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        from inference import scale_sigmoid

        offsets = SHORT + [(10, 0, 0), (0, 10, 0), (0, 0, 10)]
        aff = rotation_average(lambda x: scale_sigmoid(self.net(x))[0, :6].float(), x, offsets, 0, 1)
        return torch.logit(aff)[None] / 0.2  # patched_inference applies scale_sigmoid


def banis_block(image, task, path):
    from BANIS import BANIS
    from inference import patched_inference

    from neuronflow.model import run_path

    model = RotationAverage(BANIS.load_from_checkpoint(run_path(path), map_location="cpu").model.cuda().eval())
    X, Y, Z = image.shape[:3]
    i, j = divmod(task, 4)
    lo, hi = (X * i // 4, Y * j // 4), (X * (i + 1) // 4, Y * (j + 1) // 4)
    first = [max(0, v - 64) for v in lo]
    aff = patched_inference(image[first[0] : hi[0] + 64, first[1] : hi[1] + 64], model, divide=255)
    aff = aff[:, lo[0] - first[0] : hi[0] - first[0], lo[1] - first[1] : hi[1] - first[1]]
    return (slice(0, Z), slice(lo[1], hi[1]), slice(lo[0], hi[0])), aff[[2, 1, 0, 3, 4, 5]].transpose(0, 3, 2, 1)


def predict(args):
    image = zarr.open(f"{args.cube}/data.zarr", mode="r")["img"]
    shape = (3 + len(SETTINGS[args.model][0]), *image.shape[2::-1])
    out = zarr.open_array(f"{args.out}/aff.zarr", mode="a", shape=shape, chunks=(1, 64, 750, 750), dtype=np.uint8)
    region = {"neuronflow": neuronflow_slab, "banis": banis_block}[args.model]
    for task in range(args.task, {"neuronflow": -(-shape[1] // 64), "banis": 16}[args.model], args.n_tasks):
        box, aff = region(image, task, args.ckpt)
        out[(slice(None), *box)] = np.round(aff * 255).astype(np.uint8)  # as in the runs of the paper


@numba.njit
def grow(seg, aff, threshold):
    """breadth-first growth of all segments into the background, over edges of at least this affinity"""
    (Z, Y, X), queue, head, tail = seg.shape, np.empty(1 << 30, np.int64), 0, 0

    def free_neighbour(z, y, x, k):
        """the voxel in direction k (+z, -z, +y, -y, +x, -x) and whether the segment grows into it"""
        axis, step = k // 2, 1 - 2 * (k % 2)
        p = (z + step * (axis == 0), y + step * (axis == 1), x + step * (axis == 2))
        if not (0 <= p[0] < Z and 0 <= p[1] < Y and 0 <= p[2] < X) or seg[p]:
            return p, False
        return p, aff[axis, min(z, p[0]), min(y, p[1]), min(x, p[2])] >= threshold

    for z, y, x in np.ndindex(seg.shape):
        if seg[z, y, x]:
            for k in range(6):
                if free_neighbour(z, y, x, k)[1]:
                    queue[tail % len(queue)] = (z * Y + y) * X + x
                    tail += 1
                    break
    while head < tail:
        i = queue[head % len(queue)]
        head += 1
        z, y, x = i // (Y * X), i // X % Y, i % X
        for k in range(6):
            p, free = free_neighbour(z, y, x, k)
            if free:
                seg[p] = seg[z, y, x]
                queue[tail % len(queue)] = (p[0] * Y + p[1]) * X + p[2]
                tail += 1
                assert tail - head < len(queue)


@numba.njit
def contacts(seg, aff, offsets, n_short):
    """touching segments (u * n + v), and the sum and number of their short-range and long-range affinities"""
    found = numba.typed.Dict.empty(numba.int64, numba.int64[:])
    n = np.int64(seg.max()) + 1
    for c, o in enumerate(offsets):
        k = 2 * (c >= n_short)
        for z, y, x in np.ndindex(seg.shape[0] - o[0], seg.shape[1] - o[1], seg.shape[2] - o[2]):
            u, v = np.int64(seg[z, y, x]), np.int64(seg[z + o[0], y + o[1], x + o[2]])
            if u and v and u != v:
                key = min(u, v) * n + max(u, v)
                if key not in found:
                    if k:
                        continue
                    found[key] = np.zeros(4, np.int64)
                found[key][k] += aff[c, z, y, x]
                found[key][k + 1] += 1
    keys, sums = np.empty(len(found), np.int64), np.empty((len(found), 4), np.int64)
    for i, (key, value) in enumerate(found.items()):
        keys[i], sums[i] = key, value
    return keys, sums, n


def agglomerate(keys, sums, n, weight, last):
    """merges the two segments with the highest mean affinity until it falls below `last`"""

    def priority(s):
        return s[0] / s[1] / 255 - (weight * (1 - s[2] / s[3] / 255) if s[3] else 0.0)

    graph, heap = collections.defaultdict(dict), []
    for key, s in sorted(zip(keys.tolist(), sums.tolist())):
        u, v = divmod(key, n)
        graph[u][v] = graph[v][u] = edge = [s, len(heap), 0]
        heap.append((-priority(edge[0]), edge[1], 0, u, v))
    heapq.heapify(heap)
    parent = np.arange(n)
    while heap and -heap[0][0] >= last:
        _, number, version, a, b = heapq.heappop(heap)
        if graph[a].get(b, [0, -1, 0])[1:] != [number, version]:
            continue
        if len(graph[a]) < len(graph[b]):
            a, b = b, a
        parent[b] = a
        del graph[a][b]
        for x, edge in graph.pop(b).items():
            if x == a:
                continue
            del graph[x][b]
            if x in graph[a]:
                edge = [[s + t for s, t in zip(graph[a][x][0], edge[0])], *graph[a][x][1:]]
            edge[2] += 1
            graph[a][x] = graph[x][a] = edge
            heapq.heappush(heap, (-priority(edge[0]), edge[1], edge[2], a, x))
    while (parent != parent[parent]).any():
        parent = parent[parent]
    return parent


def segment_affinities(aff, long_range, components, growth, weight, last):
    from inference import compute_connected_component_segmentation

    strong = aff[:3] > round(components * 255)
    strong[0, -1] = strong[1, :, -1] = strong[2, :, :, -1] = False
    seg = compute_connected_component_segmentation(strong)
    del strong
    grow(seg, aff, round(growth * 255))
    return agglomerate(*contacts(seg, aff, np.array(SHORT + long_range), 3), weight, last).astype(np.uint32)[seg]


def segment(args):
    seg = segment_affinities(zarr.open(f"{args.out}/aff.zarr", mode="r")[:], *SETTINGS[args.model])
    zarr.create_array(f"{args.out}/seg.zarr", data=seg, chunks=(256,) * 3, overwrite=True)
    graph = pickle.load(open(f"{args.cube}/skeleton.pkl", "rb"))
    x, y, z = np.array([graph.nodes[node]["index_position"] for node in graph]).T
    np.save(f"{args.out}/nodes.npy", seg[z, y, x])  # for score_nodes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("predict", "segment"))
    p.add_argument("model", choices=SETTINGS)
    p.add_argument("cube", help="e.g. NISB/base/test/seed101")
    p.add_argument("out", help="folder for aff.zarr, seg.zarr and nodes.npy")
    p.add_argument("--ckpt", help="predict: fig2c/neuronflow_nisb.pt or fig2c/banis_l_star_nisb.ckpt")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--n_tasks", type=int, default=1)
    args = p.parse_args()
    {"predict": predict, "segment": segment}[args.step](args)
