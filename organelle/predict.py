"""Organelle probabilities (x 255; class, z, y, x) on the j0126 ground-truth cubes. NF_RAW_MAG1: raw images."""

import argparse
import json
import os

import numpy as np
import torch

from neuronflow.model import NeuronFlow, run_path, to_unit
from organelle.unet import make_net
from zebra_finch.volumes import read_j0126

CUBES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "j0126_cubes.json")))
TILE = (128, 256, 256)


def load(ckpt):
    state = torch.load(run_path(ckpt), map_location="cpu", mmap=True)
    if "net" in state:
        unet = make_net()
        unet.load_state_dict(state["net"])
        unet.cuda().eval()
        return lambda tile: torch.sigmoid(unet(to_unit(torch.from_numpy(tile[None]).cuda())).float())[0, :5]
    model = NeuronFlow(ckpt, head="org")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        embedding = model.embed("j0126", (20, 10, 10))
    return lambda tile: model.predict(tile[None], embedding)[0, :5]


@torch.no_grad()
def predict(probabilities, image):
    out, n = np.zeros((5, *image.shape), np.float32), np.zeros(image.shape, np.float32)
    for index in np.ndindex(*[-(-(size - t) // (t // 2)) + 1 for size, t in zip(image.shape, TILE)]):
        lo = [min(i * (t // 2), size - t) for i, t, size in zip(index, TILE, image.shape)]
        tile = tuple(slice(a, a + t) for a, t in zip(lo, TILE))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[(slice(None), *tile)] += probabilities(np.ascontiguousarray(image[tile])).cpu().numpy()
        n[tile] += 1
    return out / n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pred", help="output folder")
    p.add_argument("name", help="suffix of the output files")
    p.add_argument("ckpt", help="a relative path is relative to NF_ROOT")
    args = p.parse_args()
    probabilities = load(args.ckpt)
    os.makedirs(args.pred, exist_ok=True)
    for name, cube in CUBES.items():
        shape, lo = np.array(cube["label_shape_zyx"]), np.array(cube["label_lo_xyz"])[::-1]
        size = np.maximum(shape + (64, 128, 128), TILE)
        pad = (size - shape) // 2
        image = read_j0126(lo - pad, lo - pad + size)
        assert image.any(), "no raw data, check NF_RAW_MAG1"
        inner = predict(probabilities, image)[(slice(None), *(slice(a, a + n) for a, n in zip(pad, shape)))]
        np.save(f"{args.pred}/{name}_{args.name}.npy", np.round(inner * 255).astype(np.uint8))
        print(f"{name}: mean probabilities {inner.mean((1, 2, 3), dtype=float).round(3).tolist()}", flush=True)
