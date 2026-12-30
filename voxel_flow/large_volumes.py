"""Cubes of up to 1,024^3 voxels generated from noise, by a cascade of scales or from a generated latent."""

import argparse
import itertools
import math

import numpy as np
import torch
import zarr
from tqdm import tqdm

from voxel_diffusion.model import MedNeXt, load
from voxel_flow.flow import integrate

SIZES = dict(width=64, depths=(3, 4, 8, 8, 8), expansions=(3, 4, 8, 8, 8))
CODE_BITS, TILE, OVERLAP = 4, 128, 32
CHANNELS = 1 + CODE_BITS
LATENT_CHANNELS, LATENT_STRIDE = 4, 16
DESCRIPTORS = 32


@torch.no_grad()
def sample(net, noise, steps, passes=1, given=None, fixed=None, cond=None, **inputs):
    def velocity(x, t):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return net(x if cond is None else torch.cat([x, cond], 1), t[None], **inputs)

    times = 0.5 * (1 - torch.cos(torch.linspace(0, 1, steps + 1, device="cuda") * math.pi))
    return integrate(velocity, noise, times, given, fixed, noise, lambda t, t_next: passes if t_next < 1 else 1)


def generate(net, noise, steps, passes, tile_inputs):
    volume, done, size = noise.copy(), np.zeros(noise.shape[1:], bool), noise.shape[1]
    starts = sorted({*range(0, size - TILE, TILE - OVERLAP), size - TILE})
    for corner in tqdm(list(itertools.product(starts, repeat=3))):
        box = tuple(slice(c, c + TILE) for c in corner)
        start, given = (torch.from_numpy(a[(slice(None), *box)]).cuda()[None] for a in (noise, volume))
        overlap = dict(given=given, fixed=torch.from_numpy(done[box]).cuda(), passes=passes) if done[box].any() else {}
        tile = sample(net, start, steps, **overlap, **tile_inputs(corner))
        volume[(slice(None), *box)] = tile[0].float().cpu().numpy()
        done[box] = True
    return volume


def save(out, level, volume):
    out.create_array(f"image_{level}x", data=np.rint(volume[0].clip(0, 1) * 255).astype(np.uint8), chunks=(TILE,) * 3)
    code = sum((bit > 0.5).astype(np.uint8) << k for k, bit in enumerate(volume[1:]))
    out.create_array(f"code_{level}x", data=code, chunks=(TILE,) * 3)


def cascade(a, out):
    seed, volume = 42 + a.seed, None
    torch.manual_seed(seed)
    net = load(MedNeXt(2 * CHANNELS + 2, CHANNELS, **SIZES, scalars=2 * (DESCRIPTORS + 1)), a.weights)
    for i, (level, passes) in enumerate(((8, 1), (4, 2), (2, 2), (1, 1))):
        size, rng, coarse = TILE * 2**i, np.random.default_rng(seed + i), volume
        if size > a.size:
            break
        noise = np.stack([rng.standard_normal((size,) * 3).astype(np.float16) for _ in range(CHANNELS)])
        scalars = torch.zeros(1, 2 * (DESCRIPTORS + 1), device="cuda")
        scalars[0, DESCRIPTORS], scalars[0, -1] = math.log2(level), 1

        def tile_inputs(corner):
            if coarse is None:
                return dict(cond=torch.zeros(1, CHANNELS + 2, *(TILE,) * 3, device="cuda"), scalars=scalars)
            x = torch.from_numpy(coarse[(slice(None), *(slice(c // 2, (c + TILE) // 2) for c in corner))]).cuda()
            for axis in (1, 2, 3):
                x = x.repeat_interleave(2, axis)
            given = torch.ones_like(x[:1])
            return dict(cond=torch.cat([x[1:], given, x[:1], given])[None], scalars=scalars)

        volume = generate(net, noise, 100, passes, tile_inputs)
        save(out, level, volume)


def latent(a, out):
    generator = torch.Generator(device="cuda").manual_seed(42 + a.seed)
    noise = torch.randn((1, LATENT_CHANNELS, 128, 128, 128), device="cuda", generator=generator)
    z = sample(load(MedNeXt(LATENT_CHANNELS, LATENT_CHANNELS, **SIZES), a.latent_model), noise, 100)
    first, scalars = 64 - a.size // LATENT_STRIDE // 2, torch.zeros(1, 2 * DESCRIPTORS, device="cuda")

    def tile_inputs(corner):
        box = tuple(slice(first + c // LATENT_STRIDE, first + (c + TILE) // LATENT_STRIDE) for c in corner)
        return dict(latent=z[(slice(None), slice(None), *box)], scalars=scalars)

    torch.manual_seed(a.seed)
    noise = torch.randn(CHANNELS, a.size, a.size, a.size).numpy()
    net = MedNeXt(CHANNELS, CHANNELS, **SIZES, scalars=2 * DESCRIPTORS, latent_channels=LATENT_CHANNELS)
    net = load(net, a.weights)
    save(out, 1, generate(net, noise, 20, 3, tile_inputs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("cascade", "latent"))
    p.add_argument("weights")
    p.add_argument("out")
    p.add_argument("--latent_model", help="mode latent: the model that generates the latent")
    p.add_argument("--size", type=int, default=1024, choices=(128, 256, 512, 1024), help="edge length of the cube")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    {"cascade": cascade, "latent": latent}[args.mode](args, zarr.open_group(args.out, mode="w"))
