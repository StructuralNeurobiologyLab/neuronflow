"""Barcodes, shape descriptors and conditioning masks."""

import math

import cc3d
import numpy as np
import torch

BITS = 8
WIDTHS = {"raw": 1, "rank_emb": BITS, "fg": 1, "mito": 1, "synapse": 1, "affinities": 3}
COND_COMPONENTS = ("raw", "rank_emb")
STATS_KEYS = ["count_large_1pct", "count_touching_2_faces"] + [
    f"{p}_{s}" for p in ("bg", "fg1", "fg2", "fg3", "fg4", "fg5") for s in ("vol", "disp", "lmin", "lmax", "sv")
]


def compute_rank_embedding(seg, generator=None):
    codes = torch.zeros_like(seg)
    for b in range(len(seg)):
        ids, inverse = torch.unique(seg[b], return_inverse=True)
        code = torch.zeros(len(ids), dtype=torch.long, device=seg.device)
        fg = ids != 0
        code[fg] = torch.randint(1, 2**BITS, (int(fg.sum()),), device=seg.device, generator=generator)
        codes[b] = code[inverse].view(seg[b].shape)
    return torch.stack([(codes >> i) & 1 for i in range(BITS)], 1).float()


def rank_emb_to_seg(rank_emb):
    bits = np.asarray(rank_emb) > 0.5
    codes = sum(bits[c].astype(np.int32) << c for c in range(len(bits)))
    return connected_components(codes)


def connected_components(labels):
    seg = cc3d.connected_components(labels.astype(np.int32), connectivity=6, out_dtype=np.uint32)
    cc3d.dust(seg, threshold=2, connectivity=6, in_place=True)
    return seg.astype(np.int64)


def axis_slab(axis, start, stop):
    return (slice(None),) * axis + (slice(start, stop),)


def compute_affinities(seg):
    """1 where a voxel and the next one along x, y or z belong to the same object"""
    affs = torch.zeros(len(seg), 3, *seg.shape[1:], device=seg.device)
    for axis in range(1, 4):
        lo, hi = axis_slab(axis, None, -1), axis_slab(axis, 1, None)
        affs[:, axis - 1][lo] = ((seg[lo] == seg[hi]) & (seg[lo] != 0)).float()
    return affs


def surface_voxels(seg):
    different = torch.zeros_like(seg, dtype=torch.bool) if torch.is_tensor(seg) else np.zeros(seg.shape, bool)
    for axis in range(3):
        lo, hi = axis_slab(axis, None, -1), axis_slab(axis, 1, None)
        changes = seg[lo] != seg[hi]
        different[lo] |= changes
        different[hi] |= changes
    return different


def get_comprehensive_stats(seg, top_k=5):
    ids, counts = np.unique(seg, return_counts=True)
    bg_size, fg_ids, fg_counts = int(counts[ids == 0].sum()), ids[ids != 0], counts[ids != 0]
    order = np.argsort(fg_counts)[::-1]
    faces = [seg[0], seg[-1], seg[:, 0], seg[:, -1], seg[:, :, 0], seg[:, :, -1]]
    face_ids = np.concatenate([np.unique(f) for f in faces])
    _, touch_counts = np.unique(face_ids[face_ids != 0], return_counts=True)
    surface = surface_voxels(seg)
    diagonal, center = np.sqrt(sum(s**2 for s in seg.shape)), np.array(seg.shape) / 2.0

    def props(segment, count):
        if count == 0:
            return [0.0] * 5
        mask = seg == segment
        coords = np.argwhere(mask)
        centroid = coords.mean(axis=0)
        lmin = lmax = 0.0
        if count > 3:
            centered = coords - centroid
            lmax, _, lmin = np.sqrt(np.abs(np.linalg.eigvalsh((centered.T @ centered) / count)))[::-1]
        return [count / seg.size, np.linalg.norm(centroid - center) / diagonal, lmin, lmax, surface[mask].sum() / count]

    stats = [np.sum(fg_counts > 0.01 * seg.size), np.sum(touch_counts >= 2), *props(0, bg_size)]
    for i in range(top_k):
        stats += props(fg_ids[order[i]], fg_counts[order[i]]) if i < len(order) else props(0, 0)
    return np.array(stats, dtype=np.float32)


MASK_WEIGHTS = {
    "full": 0.10,
    "slab": 0.20,
    "halfspace": 0.20,
    "box": 0.10,
    "lattice": 0.05,
    "scatter": 0.20,
    "surface": 0.15,
}
P_BOTH, P_IMG, P_SEG, P_NONE = 0.30, 0.20, 0.30, 0.20


def rand():
    return float(torch.rand(1).item())


def randint(lo, hi):
    return int(torch.randint(lo, hi, (1,)).item())


def log_uniform(lo, hi):
    return lo if hi <= lo else math.exp(torch.empty(1).uniform_(math.log(lo), math.log(hi)).item())


def box_mask(shape, device, *index):
    mask = torch.zeros(shape, device=device)
    mask[index] = 1.0
    return mask


def random_mask(family, seg):
    shape, device = tuple(seg.shape), seg.device
    if family == "full":
        return torch.ones(shape, device=device)
    if family == "slab":
        ax = randint(0, 3)
        thick = max(1, min(round(log_uniform(1.0, max(1.0, shape[ax] / 2.0))), shape[ax] - 1))
        start = randint(0, shape[ax] - thick + 1)
        return 1.0 - box_mask(shape, device, *axis_slab(ax, start, start + thick))
    if family == "halfspace":
        union = rand() < 0.5
        m = (torch.zeros if union else torch.ones)(shape, device=device)
        for ax in torch.randperm(3)[: randint(1, 4)].tolist():
            size = shape[ax]
            cut = size // 2 if rand() < 0.25 else randint(size // 4, max(size // 4 + 1, 3 * size // 4))
            half = box_mask(shape, device, *(axis_slab(ax, 0, cut) if rand() < 0.5 else axis_slab(ax, cut, size)))
            m = torch.clamp(m + half, 0.0, 1.0) if union else m * half
        return m
    if family == "box":
        center = [randint(d // 4, max(d // 4 + 1, 3 * d // 4)) for d in shape]
        extent = [randint(d // 4, max(d // 4 + 1, int(d / 1.2))) for d in shape]
        lo = [0 if rand() < 0.3 else max(0, c - e // 2) for c, e in zip(center, extent)]
        hi = [d if rand() < 0.3 else min(d, c + e // 2) for d, c, e in zip(shape, center, extent)]
        if lo == [0, 0, 0] and hi == list(shape):
            ax = randint(0, 3)
            if rand() < 0.5:
                lo[ax] = 1
            else:
                hi[ax] = shape[ax] - 1
        m = box_mask(shape, device, *(slice(a, b) for a, b in zip(lo, hi)))
        return 1.0 - m if rand() < 0.5 else m
    if family == "lattice":
        step = 2 ** randint(1, max(1, min(5, int(math.log2(max(2, min(shape)))))) + 1)
        ox, oy, oz = torch.randint(0, step, (3,)).tolist()
        return box_mask(shape, device, slice(ox, None, step), slice(oy, None, step), slice(oz, None, step))
    pool = None
    if family == "surface":
        side = randint(0, 3)
        pool = surface_voxels(seg) & (seg > 0 if side == 1 else seg <= 0 if side == 2 else True)
        pool = pool if bool(pool.any()) else None
    given = torch.rand(shape, device=device) < log_uniform(1e-4 if pool is None else 1e-3, 1.0)
    m = (given if pool is None else given & pool).float()
    if not m.any():
        candidates = torch.ones_like(m).nonzero() if pool is None else pool.nonzero()
        m[tuple(candidates[randint(0, len(candidates))])] = 1.0
    elif m.all():
        m.view(-1)[randint(0, m.numel())] = 0.0
    return m


def sample_conditioning(seg):
    n = len(seg)
    p = torch.tensor(list(MASK_WEIGHTS.values())).cumsum(0)
    family = (torch.rand(n, 1) >= p).sum(1).clamp(max=len(MASK_WEIGHTS) - 1)
    mask = torch.stack([random_mask(list(MASK_WEIGHTS)[f], s) for f, s in zip(family, seg)])[:, None]
    p = torch.tensor((P_BOTH, P_IMG, P_SEG, P_NONE), device=seg.device).cumsum(0)
    case = (torch.rand(n, 1, device=seg.device) >= p).sum(1).clamp(max=3).view(n, 1, 1, 1, 1)
    return mask * ((case == 0) | (case == 1)), mask * ((case == 0) | (case == 2))


def stack_cond(values, masks):
    return torch.cat([c for v, m in zip(values, masks) for c in (v * m, m)], dim=1)
