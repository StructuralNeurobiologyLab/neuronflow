"""Writes real, reconstructed and generated j0126 volumes (128 x 256 x 256; z, y, x) and their segmentation."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import zarr

from neuronflow.generate import Generator
from neuronflow.model import NeuronFlow, load_autoencoder, offsets, to_unit
from neuronflow.volumes import drop_small, mutex_watershed
from training.prepare import SOURCES

VOXEL_SIZE = (20, 10, 10)


def real_volumes():
    """nine sets of 32 volumes, all from different places of the j0126 validation box"""
    images = zarr.open(f"{SOURCES}/j0126_val/img.zarr", mode="r")
    sets = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_volumes.json")))
    for i, origins in enumerate(sets):
        volumes = [images[x : x + 256, y : y + 256, z : z + 128].transpose(2, 1, 0) for z, y, x in origins[: args.n]]
        yield f"real{i}", np.stack(volumes)


@torch.no_grad()
def reconstruct(autoencoder, volumes):
    out = []
    for v in volumes:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = autoencoder.dec(autoencoder.encode(to_unit(torch.from_numpy(v)[None].cuda()))[0])
        out.append(((y.float().clamp(-1, 1)[0, 0] + 1) * 127.5).round().byte().cpu().numpy())
    return np.stack(out)


def generate(*generator):
    g = Generator(*generator)
    return np.stack([g(steps=args.steps)[0].round().byte().cpu().numpy() for _ in range(args.n)])


def segment(aff, offs):
    background = aff[:3].astype(np.float32).mean(0) < 0.3
    seg = drop_small(mutex_watershed(aff, offs, background), 1000)
    return np.unique(seg, return_inverse=True)[1].reshape(seg.shape).astype(np.uint32)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("--n", type=int, default=32, help="volumes per set")
    p.add_argument("--steps", type=int, default=50, help="Euler steps")
    p.add_argument("--processes", type=int, default=6)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    volumes = dict(real_volumes())
    for name, path in (("rec_nfvae", "runs/vae_multi_gan/vae_ema.pt"), ("rec_j0126vae", "runs/vae3d_gan/vae_ema.pt")):
        volumes[name] = reconstruct(load_autoencoder(path, "cuda"), volumes["real1"])
    volumes["gen_j0126"] = generate("runs/dit3d_main/ema.pt", None, None, 3000)
    volumes["gen_nf"] = generate("runs/multi_aff/ema.pt", "j0126", VOXEL_SIZE, 2000)
    if os.path.exists(f"{args.out}/vol_gen_voxel.npy"):
        volumes["gen_voxel"] = np.load(f"{args.out}/vol_gen_voxel.npy")
    network = NeuronFlow()
    embedding = network.embed("j0126", VOXEL_SIZE)
    with ProcessPoolExecutor(args.processes) as pool:
        for name, v in volumes.items():
            affs = [network.predict(x[None], embedding)[0].half().cpu().numpy() for x in v]
            np.save(f"{args.out}/vol_{name}.npy", v)
            seg = np.stack(list(pool.map(segment, affs, [offsets(VOXEL_SIZE)] * len(affs))))
            np.savez_compressed(f"{args.out}/seg_{name}.npz", seg=seg)
            print(name, "done", flush=True)
