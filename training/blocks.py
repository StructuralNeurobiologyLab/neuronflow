"""Training blocks (n, 256, 512, 512; z, y, x), their latents, and crops of 128 x 256 x 256 voxels."""

import functools
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from neuronflow.model import run_path

DATA = run_path("data")
MULTI = os.environ.get("NF_MULTI", run_path("multi"))
LEVELS, LEVEL_P = (1, 2, 4), (0.5, 0.3, 0.2)


@functools.lru_cache(None)
def open_blocks(name, folder):
    return np.load(f"{folder}/{name}.npy", mmap_mode="r")


@functools.lru_cache(None)
def block_info(name, folder):
    return json.load(open(f"{folder}/{name}.json"))


def oriented(block, variant):
    block = np.rot90(block, variant % 4, axes=(1, 2))
    return block[::-1] if variant >= 4 else block


def draw_crop(rng, n_blocks, n_variants):
    i, variant, cells = rng.integers(n_blocks), rng.integers(n_variants), rng.integers(0, 33, 3)
    return (
        i,
        variant,
        tuple(slice(a, a + 32) for a in cells),
        tuple(slice(f * a, f * (a + 32)) for f, a in zip((4, 8, 8), cells)),
    )


def read_latent(name, folder, i, variant, cells):
    return open_blocks("lat_" + name, folder)[i, variant][(slice(None), *cells)].astype(np.float32)


def read_crop(name, folder, i, variant, voxels):
    return np.ascontiguousarray(oriented(open_blocks(name, folder)[i], variant)[voxels])


def held_out_crops(shape, n):
    block, rng = np.load(f"{DATA}/test_block.npy", mmap_mode="r"), np.random.default_rng(123)
    crops = []
    for _ in range(n):
        o = [rng.integers(0, a - b + 1) for a, b in zip(block.shape, shape)]
        crops.append(np.asarray(block[tuple(slice(a, a + b) for a, b in zip(o, shape))]))
    return torch.from_numpy(np.stack(crops))


def random_mask(rng):
    sections, rows, box = np.zeros(128, bool), np.zeros(256, bool), np.zeros(6, np.int64)
    r = rng.random()
    if r < 0.25:
        for _ in range(rng.integers(1, 3)):
            n = rng.integers(1, 9)
            first = rng.integers(4, 124 - n)
            sections[first : first + n] = True
    elif r < 0.45:
        sections[rng.integers(2) :: 2] = True
    elif r < 0.55:
        sections[:] = True
        sections[rng.integers(4) :: 4] = False
    elif r < 0.80:
        rows[rng.integers(2) :: 2] = True
    elif r < 0.90:
        size = [rng.integers(int(0.2 * n), int(0.6 * n)) for n in (128, 256, 256)]
        first = [rng.integers(0, n - s) for n, s in zip((128, 256, 256), size)]
        box[:] = np.stack([first, np.add(first, size)], 1).ravel()
    else:
        sections[:] = True
    return sections, rows, box


def voxel_mask(sections, rows, box):
    mask = (sections[:, :, None, None] | rows[:, None, :, None]).expand(-1, 128, 256, 256).clone()
    for b, (z0, z1, y0, y1, x0, x1) in enumerate(box.tolist()):
        mask[b, z0:z1, y0:y1, x0:x1] = True
    return mask[:, None].float()


def masked_input(image, mask):
    return torch.cat([image * (1 - mask), mask], 1).to(torch.bfloat16)


# Flow matching: t = 0 is the data, t = 1 noise


def sample_times(n, dev):
    t = torch.sigmoid(torch.randn(n, device=dev))
    return 3 * t / (1 + 2 * t)


def noisy(x, noise, t):
    t = t.view(-1, 1, 1, 1, 1)
    return (1 - t) * x + t * noise


def flow_loss(velocity, x, noise, mask):
    w = 1 + 3 * F.avg_pool3d(mask, (4, 8, 8))
    return ((velocity.float() - (noise - x)) ** 2 * w).mean() / w.mean()
