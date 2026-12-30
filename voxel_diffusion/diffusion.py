"""Diffusion of images (x, y, z; values 0 to 1) in voxel space, conditioned on a segmentation and on a coarse image."""

# Schedule, loss and sampling follow recurrent-interface-network-pytorch (Copyright (c) 2022 Phil Wang, MIT License: the text of LICENSE
# applies with this name).

import itertools

import edt
import numpy as np
import torch
import torch.nn.functional as F
from skimage import measure
from tqdm import tqdm

from voxel_diffusion.model import MedNeXt, load

SEG_CHANNELS = 11


def network(coarse_image, path=None):
    net = MedNeXt(1 + SEG_CHANNELS + coarse_image, 1)
    return load(net, path) if path else net


def alpha_sigma(t):
    start, end = torch.tensor(-3.0).sigmoid(), torch.tensor(3.0).sigmoid()
    gamma = ((end - (t * 6 - 3).sigmoid()) / (end - start)).clamp(1e-9, 1.0)
    return gamma.sqrt(), (1 - gamma).sqrt()


def loss(net, image, cond):
    t = torch.rand(len(image), device=image.device)
    alpha, sigma = (x.view(-1, 1, 1, 1, 1) for x in alpha_sigma(t))
    image, noise = 2 * image - 1, torch.randn_like(image)
    predicted = net(torch.cat([alpha * image + sigma * noise, cond], 1), t)
    errors = F.mse_loss(predicted, alpha * noise - sigma * image, reduction="none").mean((1, 2, 3, 4))
    snr = (alpha / sigma).square().flatten()
    return (errors * snr.clamp(max=5) / (snr + 1)).mean()


@torch.no_grad()
def sample(net, noise, cond=None, steps=100, guidance=0.0, fixed=None, passes=1):
    """noise holds the given image where fixed is True; passes: RePaint passes per step"""
    nothing = noise.new_zeros(len(noise), net.stem.in_channels - 1, *noise.shape[2:])
    cond, x, times = nothing if cond is None else cond, noise.clone(), torch.linspace(1, 0, steps + 1, device="cuda")
    if fixed is not None:
        given, given_noise = 2 * noise[fixed] - 1, torch.randn_like(noise[fixed])
    for t, t_next in itertools.pairwise(times):
        (alpha, sigma), (alpha_next, sigma_next) = alpha_sigma(t), alpha_sigma(t_next)
        n = passes if fixed is not None and t_next > 0 else 1
        for i in range(n):
            v = net(torch.cat([x, cond if guidance == 0 else nothing], 1), t[None].expand(len(x)))
            if guidance:
                v = (1 + guidance) * net(torch.cat([x, cond], 1), t[None].expand(len(x))) - guidance * v
            image = (alpha * x - sigma * v).clamp(-1, 1)
            x = image * alpha_next + (x - alpha * image) / sigma.clamp(min=1e-10) * sigma_next
            if fixed is not None:
                again = i < n - 1
                if again:
                    beta = (1 - (alpha / alpha_next) ** 2).clamp(min=0)
                    x = x * (1 - beta).sqrt() + torch.randn_like(x) * beta.sqrt()
                a, s = (alpha, sigma) if again else (alpha_next, sigma_next)
                x[fixed] = a * given + s * given_noise
    x = (x + 1) / 2
    if fixed is not None:
        x[fixed] = noise[fixed]
    return x


def segmentation_features(seg):
    """random code of every segment (8 channels), boundaries, distances to the boundary inside and outside"""
    different = np.zeros(seg.shape, bool)
    for axis in range(3):
        a, b = (np.moveaxis(different, axis, 0)[s] for s in (slice(None, -1), slice(1, None)))
        change = np.diff(seg, axis=axis) != 0
        a |= np.moveaxis(change, axis, 0)
        b |= np.moveaxis(change, axis, 0)
    labels = measure.label(seg, connectivity=1)
    codes = np.random.randn(len(np.unique(labels)) + 1, 8).astype(np.float16)
    codes[0] = -5
    channels = [((seg > 0) & different) * 2 - 1]
    channels += [(edt.edt(x, black_border=True) + 1) / seg.shape[-1] for x in (labels, labels == 0)]
    return np.concatenate([codes[labels].transpose(3, 0, 1, 2), channels]).astype(np.float16)


def tile_starts(size, tile, overlap):
    starts = [0]
    while starts[-1] + tile <= size and starts[-1] + tile - overlap < size - tile:
        starts.append(starts[-1] + tile - overlap)
    return sorted({*starts, max(0, size - tile)})


def generate(net, seg, coarse=None, steps=100, guidance=0.0, passes=1, tile=256, overlap=64, in_order=True):
    """Image of a whole segmentation. guidance: a number, or a function of the corner of a tile."""
    starts = [tile_starts(n, tile, overlap) for n in seg.shape]
    if not in_order:
        starts = [list(set(s)) for s in starts]
    volume, done = np.random.randn(*seg.shape).astype(np.float32), np.zeros(seg.shape, bool)
    for corner in tqdm(list(itertools.product(*starts))):
        box = tuple(slice(c, c + tile) for c in corner)
        cond = torch.from_numpy(segmentation_features(seg[box])).cuda()[None]
        if coarse is not None:
            cond = torch.cat([cond, torch.from_numpy(coarse[box]).cuda()[None, None]], 1)
        noise, fixed = (torch.from_numpy(a[box]).cuda()[None, None] for a in (volume, done))
        w = guidance(corner) if callable(guidance) else guidance
        volume[box] = sample(net, noise, cond, steps, w, fixed, passes)[0, 0].cpu().numpy()
        done[box] = True
    return volume
