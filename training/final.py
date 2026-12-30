"""NeuronFlow: transformer and affinity head, trained jointly on several data sets."""

import copy
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from neuronflow.model import (
    DATASETS,
    N_AFFINITIES,
    Net,
    latent_stats,
    load_autoencoder,
    offsets,
    run_path,
    source_vector,
    to_unit,
)
from training.blocks import (
    LEVEL_P,
    LEVELS,
    MULTI,
    block_info,
    draw_crop,
    flow_loss,
    masked_input,
    noisy,
    open_blocks,
    random_mask,
    read_crop,
    read_latent,
    sample_times,
    voxel_mask,
)
from training.run import Run, ddp, init_distributed, make_loader, optimize, parser, update_ema, worker_rng


T_SEG = 0.3  # time t of the clean latents that are segmented
NEAR_NM = 50.0  # unlabelled voxels up to here from a label count as background


def dataset_index(name):
    return DATASETS.index(name) if name in DATASETS else len(DATASETS)


def one_segment(seg):
    seg = seg[::4, ::8, ::8]
    return np.bincount(seg.ravel()).max() > 0.9 * seg.size


class Crops(torch.utils.data.IterableDataset):
    def __init__(self, args, labels):
        self.args, self.labels = args, labels

    def __iter__(self):
        from scipy import ndimage

        a, rng = self.args, worker_rng(100 if self.labels else 0)
        w = {d: 1.5 if d == "liconn" else 1.0 for d in a.datasets if d != "j0126" or not self.labels}
        p = np.array(list(w.values())) / sum(w.values())
        while True:
            dataset, level = list(w)[rng.choice(len(w), p=p)], rng.choice(LEVELS, p=LEVEL_P)
            if self.labels and dataset == "liconn" and level == 1:
                continue  # LICONN is labelled at level 2
            name = f"{dataset}_train_L{level}"
            if dataset not in DATASETS and not os.path.exists(f"{MULTI}/lat_{name}.npy"):
                continue
            info = block_info(name, MULTI)
            i, variant, cells, voxels = draw_crop(rng, info["n"], a.nvar)
            voxel_size = np.array(info["resolution_nm_zyx"], np.float32)
            if self.labels:
                seg = read_crop(name + "_seg", MULTI, i, variant, voxels).astype(np.int32)
                if one_segment(seg):
                    continue
                near = np.zeros(seg.shape, bool)
                if a.bg_rep and (seg == 0).any():
                    near = (seg == 0) & (ndimage.distance_transform_edt(seg == 0, sampling=voxel_size) <= NEAR_NM)
                extra = seg, near
            else:
                extra = random_mask(rng)
            yield (
                read_latent(name, MULTI, i, variant, cells),
                read_crop(name, MULTI, i, variant, voxels),
                dataset_index(dataset),
                voxel_size,
                *extra,
            )


def balanced_bce(logits, target, valid):
    pos, neg = valid & target, valid & ~target
    n_pos, n_neg = pos.sum().clamp(min=1), neg.sum().clamp(min=1)
    loss = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
    with torch.no_grad():
        accuracy = 0.5 * ((pos & (logits > 0)).sum() / n_pos + (neg & (logits <= 0)).sum() / n_neg)
    return 0.5 * ((loss * pos).sum() / n_pos + (loss * neg).sum() / n_neg), accuracy


def pair(x, offset):
    (dz, dy, dx), (Z, Y, X) = offset, x.shape
    return x[: Z - dz, : Y - dy, : X - dx], x[dz:, dy:, dx:]


def affinity_loss(logits, seg, voxel_size, near):
    losses, accuracy = [], torch.zeros(N_AFFINITIES, device=seg.device)
    for b in range(len(seg)):
        for c, offset in enumerate(offsets(voxel_size[b].tolist())):
            (s, t), (near_s, near_t) = pair(seg[b], offset), pair(near[b], offset)
            valid, same = (s > 0) & (t > 0) | (s > 0) & near_t | (t > 0) & near_s, (s == t) & (s > 0)
            loss, acc = balanced_bce(pair(logits[b, c], offset)[0].float(), same, valid)
            losses.append(loss)
            accuracy[c] += acc / len(seg)
    return sum(losses) / len(losses), accuracy


def identity_loss(embedding, seg, temperature=0.1, n_max=512):
    total, n = 0.0, 0
    tokens = seg.view(len(seg), 16, 8, 16, 16, 16, 16).permute(0, 1, 3, 5, 2, 4, 6).reshape(len(seg), 4096, 2048)
    for b in range(len(seg)):
        label = torch.mode(tokens[b], 1).values
        purity = (tokens[b] == label[:, None]).float().mean(1)
        chosen = ((purity >= 0.7) & (label > 0)).nonzero()[:, 0]
        if len(chosen) < 16:
            continue
        chosen = chosen[torch.randperm(len(chosen), device=seg.device)[:n_max]]
        z, label = F.normalize(embedding[b, chosen].float(), dim=-1), label[chosen]
        itself = torch.eye(len(chosen), dtype=torch.bool, device=seg.device)
        similarity = (z @ z.T / temperature).masked_fill(itself, -1e4)
        positive = (label[:, None] == label[None]) & ~itself
        has = positive.any(1)
        if not has.any():
            continue
        log_p = similarity - torch.logsumexp(similarity, 1, keepdim=True)
        total = total - ((log_p * positive).sum(1)[has] / positive.sum(1)[has]).mean()
        n += 1
    return total / max(n, 1) + 0 * embedding.float().sum()


@torch.no_grad()
def validate(logits, dev, datasets=DATASETS):
    out, crop = {}, (slice(64, 192), slice(128, 384), slice(128, 384))
    for d in datasets:
        if not os.path.exists(f"{MULTI}/{d}_val_L1.json"):
            continue
        name, source = f"{d}_val_L1", torch.tensor([dataset_index(d)], device=dev)
        info = block_info(name, MULTI)
        voxel_size = torch.tensor([info["resolution_nm_zyx"]], device=dev, dtype=torch.float32)
        accuracy, n = torch.zeros(N_AFFINITIES, device=dev), min(2, info["n"])
        for i in range(n):
            image, seg = (
                torch.from_numpy(open_blocks(f, MULTI)[i][crop].astype(t))[None].to(dev)
                for f, t in ((name, np.uint8), (name + "_seg", np.int32))
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                near = torch.zeros_like(seg, dtype=torch.bool)
                accuracy += affinity_loss(logits(image, source, voxel_size), seg, voxel_size, near)[1] / n
        out[d] = round(float(accuracy[:3].mean()), 3), round(float(accuracy[3:].mean()), 3)
    return out


def parse_args(organelles):
    p = parser(organelles.__doc__ if organelles else __doc__, hours=48, warmup=500, workers=5)
    p.add_argument("--init", default="", help="ema.pt of stage 5 (inpainting)")
    p.add_argument("--init_net", default="", help="ema.pt of this stage")
    p.add_argument("--nvar", type=int, default=4, help="encoded orientation variants")
    p.add_argument("--datasets", type=lambda s: s.split(","), default=DATASETS, help="names of the blocks")
    p.add_argument("--bg", type=int, default=4, help="generation samples per GPU")
    p.add_argument("--ba", type=int, default=2, help="affinity samples per GPU")
    p.add_argument(
        "--bg_rep", type=int, default=1, help="1: unlabelled voxels up to 50 nm from a label count as background"
    )
    p.add_argument("--lr", type=float, default=5e-5, help="of the transformer")
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--zero", type=int, default=0, help="1: distribute the optimizer state over the GPUs (ZeRO)")
    p.add_argument("--head_ckpt", type=int, default=0, help="1: activation checkpointing of the heads")
    p.add_argument(
        "--keep_ema_from", type=int, default=0, help="keep ema_stepN.pt of every validation from this step on (0: none)"
    )
    if organelles:
        organelles.add_args(p)
    args = p.parse_args()
    for d in args.datasets:
        assert d in DATASETS or glob.glob(f"{MULTI}/lat_{d}_train_L*.npy"), f"no latents of {d} in {MULTI}"
    return args


def main(organelles=None):
    args = parse_args(organelles)
    rank, world, dev = init_distributed()
    net = Net(organelles=bool(organelles), act_ckpt=True)
    if args.init:
        net.dit.load_state_dict(torch.load(run_path(args.init), map_location="cpu")["ema"])
    if args.init_net:
        start = torch.load(run_path(args.init_net), map_location="cpu")
        missing = net.load_state_dict(start["ema"], strict=False)
        assert not missing.unexpected_keys and all(k.startswith("org.") for k in missing.missing_keys), missing
    stats = start["lat_stats"] if args.init_net else json.load(open(f"{MULTI}/lat_j0126_train_L1.json"))
    mean, std = latent_stats(stats, dev)
    net.aff.act_ckpt = bool(args.head_ckpt)
    if organelles:
        net.org.act_ckpt = bool(args.head_ckpt)
    net = net.to(dev)
    groups = [
        dict(params=list(net.dit.parameters()), lr=args.lr),
        dict(params=[q for n, q in net.named_parameters() if not n.startswith("dit.")], lr=3e-4),
    ]
    settings = dict(lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    if args.zero:
        from torch.distributed.optim import ZeroRedundancyOptimizer

        opt = ZeroRedundancyOptimizer(groups[0]["params"], optimizer_class=torch.optim.AdamW, **settings)
        opt.add_param_group(groups[1])
    else:
        opt = torch.optim.AdamW(groups, **settings)
    state = dict(net=net, opt=opt)
    if rank == 0:
        state["ema"] = ema = copy.deepcopy(net).eval().requires_grad_(False)
    run = Run(args, dev, state, log_every=25, lat_stats=stats)
    model = ddp(net, dev)
    loaders = [
        make_loader(Crops(args, labels=False), args.bg, args.workers, 3),
        make_loader(Crops(args, labels=True), args.ba, args.workers, 3),
    ]
    if organelles:
        loaders.append(make_loader(organelles.Crops(args), 1, args.workers, 3))
    run.say(f"{world} x ({args.bg} generation + {args.ba} affinity + {len(loaders) - 2} organelle) samples")

    def step():
        batches = [[a.to(dev, non_blocking=True) for a in next(loader)] for loader in loaders]
        (_, image, _, _, *mask), (_, _, _, voxel_size, seg, near) = batches[:2]
        latent, dataset, voxel_sizes = (torch.cat([b[i] for b in batches]) for i in (0, 2, 3))
        x = (latent - mean) / std
        seg_images = to_unit(torch.cat([b[1] for b in batches[1:]]))
        n, n_seg = args.bg, len(seg_images)
        mask = voxel_mask(*mask)
        t = torch.cat([sample_times(n, dev), torch.full((n_seg,), T_SEG, device=dev)])
        noise = torch.randn_like(x[:n])
        inputs = torch.cat([noisy(x[:n], noise, t[:n]), x[n:]])
        cond = torch.cat([masked_input(to_unit(image), mask), masked_input(seg_images, torch.zeros_like(seg_images))])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v, aff, identity, org = model(
                inputs,
                t,
                cond,
                source_vector(dataset, voxel_sizes, drop=0.1),
                seg_images.to(torch.bfloat16),
                args.ba,
                n_seg - args.ba,
            )
        loss_aff, accuracy = affinity_loss(aff, seg, voxel_size, near)
        values = dict(
            flow=flow_loss(v[:n], x[:n], noise, mask),
            aff=loss_aff,
            id=identity_loss(identity, seg),
            acc_short=accuracy[:3].mean(),
            acc_long=accuracy[3:].mean(),
        )
        loss = values["flow"] + values["aff"] + 0.1 * values["id"]
        if organelles:
            values["organelle"] = organelles.loss(org, *batches[2][4:])
            loss = loss + values["organelle"]
        optimize(opt, loss, net.parameters())
        if rank == 0:
            update_ema(ema, net, args.ema, run.step + 1)
        return values

    def export(name="ema.pt"):
        run.save(name, ema=ema.state_dict(), args=dict(vars(args), t_seg=T_SEG), lat_stats=stats)

    def scores():
        encoder = load_autoencoder(stats["vae"], dev).enc

        def logits(image, dataset, voxel_size):
            x = to_unit(image)
            latent = (encoder(x)[:, :16].float() - mean) / std
            return ema(
                latent,
                torch.full((1,), T_SEG, device=dev),
                masked_input(x, torch.zeros_like(x)),
                source_vector(dataset, voxel_size),
                x,
                1,
            )[1]

        if args.keep_ema_from and run.step >= args.keep_ema_from:
            export(f"ema_step{run.step:06d}.pt")
        return validate(logits, dev, args.datasets)

    run.train(step, scores, export)


if __name__ == "__main__":
    main()
