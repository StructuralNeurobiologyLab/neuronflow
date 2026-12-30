"""BANIS-L trained on NeuronFlow's five fine-tuning data sets, and its affinities of j0126 or of your own volume."""

import argparse
import copy
import itertools
import math
import os

import numpy as np
import torch
import zarr
from nnunet_mednext import create_mednext_v1
from tqdm import tqdm

from neuronflow import model, segment
from neuronflow.model import DATASETS, N_AFFINITIES, run_path, source_vector, to_unit
from training.final import Crops, affinity_loss, validate
from training.run import Run, add_run_options, init_distributed, make_loader, optimize, update_ema
from zebra_finch.volumes import inside_images

TILE, CORE = np.array((256, 256, 128)), np.array((160, 160, 96))  # x, y, z
CHANNELS = [2, 1, 0, 3, 6, 9]  # x, y, z, then x + 8, y + 8, z + 6 voxels
LONG_RANGE = [8, 8, 6]


def build():
    return create_mednext_v1(
        num_input_channels=1 + len(DATASETS) + 5,
        num_classes=N_AFFINITIES,
        model_id="L",
        kernel_size=3,
        deep_supervision=False,
    )


def load(path):
    net = build()
    net.load_state_dict(torch.load(run_path(path), map_location="cpu")["ema"])
    return net.cuda().eval()


def network_input(image, source):
    x = to_unit(image)
    return torch.cat([x, source[:, :, None, None, None].expand(-1, -1, *x.shape[2:])], 1)


def scores(net, datasets=DATASETS):
    return validate(
        lambda image, dataset, voxel_size: net(network_input(image, source_vector(dataset, voxel_size))),
        torch.device("cuda"),
        datasets,
    )


def train(args):
    rank, world, dev = init_distributed()
    args.max_steps = args.max_steps or math.ceil(919120 / world)  # crops of all GPUs, as in NeuronFlow's final stage
    net = build()
    if args.init:
        net.load_state_dict(torch.load(run_path(args.init), map_location="cpu")["ema"])
    net.do_checkpointing = True
    net = net.to(dev)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-2)
    run = Run(args, dev, dict(net=net, ema=ema, opt=opt), log_every=25)
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[dev.index])
    loader = make_loader(Crops(args, labels=True), 1, args.workers)

    def step():
        _, image, dataset, voxel_size, seg, near = (x.to(dev, non_blocking=True) for x in next(loader))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(network_input(image, source_vector(dataset, voxel_size, drop=0.1)))
        loss, accuracy = affinity_loss(logits, seg, voxel_size, near)
        optimize(opt, loss, net.parameters())
        update_ema(ema, net, 0.999, run.step + 1)
        return dict(loss=loss, acc_short=accuracy[:3].mean(), acc_long=accuracy[3:].mean())

    run.train(
        step,
        lambda: scores(ema, args.datasets),
        lambda: run.save("ema.pt", ema=ema.state_dict()),
        schedule=lambda n: 0.5 * (1 + math.cos(math.pi * n / args.max_steps)),
    )


class BanisL:
    """used by neuronflow.segment in place of NeuronFlow"""

    def __init__(self, ckpt, device):
        self.net, self.device = load(ckpt).to(device), device

    def embed(self, dataset, voxel_size):
        index = torch.tensor([DATASETS.index(dataset) if dataset else len(DATASETS)])
        return source_vector(index, torch.tensor([voxel_size], dtype=torch.float32)).to(self.device)

    @torch.no_grad()
    def predict(self, image, source):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.net(network_input(torch.from_numpy(image).to(self.device), source))
        return torch.sigmoid(logits.float())


def predict_own(args):
    os.environ.setdefault("NF_CKPT", "banis/five_datasets_L/ema.pt")
    model.NeuronFlow = BanisL
    segment.Segmentation(segment.Volume()).predict(args.gpu)


def raw_images():
    return zarr.open_array(os.environ["NF_J0126_RAW_ZARR"], mode="r")


def init(args):
    out = zarr.create_array(
        args.out, shape=(6, *raw_images().shape), chunks=(6, *CORE.tolist()), dtype="float16", fill_value=0
    )
    out.attrs["long_range"] = LONG_RANGE


@torch.no_grad()
def predict(args):
    raw, out, net = raw_images(), zarr.open_array(args.out, mode="r+"), load(args.ckpt)
    shape = np.array(raw.shape)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    unknown = torch.tensor([len(DATASETS)])
    source = source_vector(unknown, torch.tensor([[20.0, 10.0, 10.0]])).cuda()
    tiles = itertools.product(*(range(-(-n // c)) for c, n in zip(CORE, shape)))
    for index in tqdm(list(tiles)[args.task :: args.n_tasks]):
        c0 = index * CORE
        c1 = np.minimum(c0 + CORE, shape)
        t = np.clip(c0 - (TILE - CORE) // 2, 0, shape - TILE)
        tile = np.asarray(raw[tuple(slice(p, p + n) for p, n in zip(t, TILE))])
        core = tuple(slice(p, q) for p, q in zip(c0 - t, c1 - t))
        if not tile[core].any():
            continue
        x = torch.from_numpy(np.ascontiguousarray(tile.transpose(2, 1, 0))).cuda()[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(net(network_input(x, source)).float())[0, CHANNELS]
        p = (p * 255).round().cpu().numpy().transpose(0, 3, 2, 1)[(slice(None), *core)]
        p = p.astype(np.float16) / np.float16(255)
        p *= inside_images(raw, c0.tolist(), c1.tolist(), "cuda").cpu().numpy()
        out[(slice(None), *(slice(p0, q0) for p0, q0 in zip(c0, c1)))] = p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("train", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_run_options(p, hours=1e4, workers=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--init", help="ema.pt to start from, e.g. banis/five_datasets_L/ema.pt")
    p.add_argument("--datasets", type=lambda s: s.split(","), default=DATASETS, help="names of the blocks")
    p.set_defaults(function=train, nvar=4, bg_rep=1)
    p = sub.add_parser("predict_own", help="affinities of your own volume, with the variables of neuronflow.segment")
    p.add_argument("gpu", type=int, help="number of the GPU")
    p.set_defaults(function=predict_own)
    p = sub.add_parser("init", help="creates the zarr array for the affinities of j0126")
    p.add_argument("out", help="EVAL/aff6.zarr")
    p.set_defaults(function=init)
    p = sub.add_parser("predict", help="affinities of j0126")
    p.add_argument("out", help="EVAL/aff6.zarr")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--n_tasks", type=int, default=1)
    p.set_defaults(function=predict)
    args = ap.parse_args()
    function = args.__dict__.pop("function")
    function(args)
