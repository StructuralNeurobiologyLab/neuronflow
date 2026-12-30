"""Transformer on j0126 latents: from scratch, or with --inpainting its fine-tuning for missing sections."""

import copy
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuronflow.model import Transformer, latent_stats, load_autoencoder, run_path, to_unit
from training.blocks import (
    DATA,
    block_info,
    draw_crop,
    flow_loss,
    held_out_crops,
    masked_input,
    noisy,
    open_blocks,
    oriented,
    random_mask,
    read_latent,
    sample_times,
    voxel_mask,
)
from training.run import Run, ddp, init_distributed, make_loader, optimize, parser, update_ema, worker_rng

ALIGNED_BLOCK, ALIGNMENT_WEIGHT = 8, 0.5


class Crops(torch.utils.data.IterableDataset):
    def __iter__(self):
        rng, names = worker_rng(), args.sources.split(",")
        n = np.array([block_info(name, DATA)["n"] for name in names])
        while True:
            s = rng.choice(len(names), p=n / n.sum())
            i, variant, cells, (z, y, x) = draw_crop(rng, n[s], args.nvar)
            sections = z if args.inpainting else z.start + 8 * np.arange(16) + rng.integers(8)
            image = np.ascontiguousarray(oriented(open_blocks(names[s], DATA)[i], variant)[sections, y, x])
            yield read_latent(names[s], DATA, i, variant, cells), image, *(random_mask(rng) if args.inpainting else ())


class Aligned(nn.Module):
    def __init__(self, dit):
        super().__init__()
        self.dit = dit
        self.proj = nn.Sequential(
            nn.Linear(dit.dim, 2048), nn.SiLU(), nn.Linear(2048, 2048), nn.SiLU(), nn.Linear(2048, 768)
        )

    def forward(self, x, t):
        velocity, features = self.dit(x, t, features=(ALIGNED_BLOCK,))
        return velocity, self.proj(features[ALIGNED_BLOCK])


class Dino:
    def __init__(self, dev):
        sys.path.insert(0, run_path("weights/dinov2_repo"))
        from dinov2.hub.backbones import dinov2_vitb14

        self.net = dinov2_vitb14(pretrained=False)
        self.net.load_state_dict(torch.load(run_path("weights/dinov2_vitb14_pretrain.pth"), map_location="cpu"))
        self.net.to(dev).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, sections):
        x = sections.flatten(0, 1)[:, None].float() / 255
        x = F.interpolate(x, size=224, mode="bilinear", antialias=True, align_corners=False).expand(-1, 3, -1, -1)
        mean, std = (
            torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.net.forward_features((x - mean) / std)["x_norm_patchtokens"].float().reshape(-1, 16 * 256, 768)


def validation_inputs(image):
    if not args.inpainting:
        return {"generation": (None, torch.ones(len(image), 1, 32, 32, 32, device=image.device))}
    out = {}
    for name, index in (
        ("5 sections", np.s_[:, :, 62:67]),
        ("every 2nd section", np.s_[:, :, 1::2]),
        ("every 2nd row", np.s_[:, :, :, 1::2]),
    ):
        mask = torch.zeros_like(image)
        mask[index] = 1
        out[name] = masked_input(image, mask), (F.avg_pool3d(mask, (4, 8, 8)) >= 0.5).float()
    return out


@torch.no_grad()
def validate(model, x, noise, inputs):
    out = {}
    for name, (cond, w) in inputs.items():
        out[name] = []
        for t in torch.tensor([0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95], device=x.device):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                parts = [slice(i, i + 4) for i in range(0, len(x), 4)]
                v = torch.cat(
                    [
                        model(
                            noisy(x[p], noise[p], t), t.expand(len(x[p])), cond=None if cond is None else cond[p]
                        ).float()
                        for p in parts
                    ]
                )
            loss = ((v - (noise - x)) ** 2 * w).sum() / (w.sum() * x.shape[1])
            out[name].append(round(float(loss), 4))
    return out


def main():
    rank, world, dev = init_distributed()
    stats = block_info("lat_" + args.sources.split(",")[0], DATA)
    mean, std = latent_stats(stats, dev)
    crops = make_loader(Crops(), 8, args.workers)
    images = to_unit(held_out_crops((128, 256, 256), 8).to(dev))
    encoder = load_autoencoder(stats["vae"], dev).enc
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        x_val = (torch.cat([encoder(x)[:, :16].float() for x in images.split(1)]) - mean) / std
    noise_val = torch.randn(x_val.shape, generator=torch.Generator(device=dev).manual_seed(7), device=dev)
    inputs_val = validation_inputs(images) if rank == 0 else None
    del encoder

    model = Transformer(act_ckpt=True, inpainting=args.inpainting)
    if args.init:
        state = torch.load(run_path(args.init), map_location="cpu")["ema"]
        missing = model.load_state_dict(state, strict=False).missing_keys
        assert set(missing) <= {"cond_embed.weight", "cond_embed.bias"}, missing
    model = model.to(dev)
    net = model if args.inpainting else Aligned(model).to(dev)
    dino = None if args.inpainting else Dino(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    state = dict(net=net, opt=opt)
    if rank == 0:
        state["ema"] = ema = copy.deepcopy(model).eval().requires_grad_(False)
    run = Run(args, dev, state, lat_stats=stats)
    forward = torch.compile(ddp(net, dev))
    run.say(f"{sum(p.numel() for p in model.parameters()) / 1e9:.3f} B parameters, batch 8 x {world}")

    def step():
        latent, image, *mask = (a.to(dev, non_blocking=True) for a in next(crops))
        x = (latent - mean) / std
        t, noise = sample_times(len(x), dev), torch.randn_like(x)
        if args.inpainting:
            mask = voxel_mask(*mask)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = forward(noisy(x, noise, t), t, cond=masked_input(to_unit(image), mask))
            values = dict(flow=flow_loss(v, x, noise, mask))
            loss = values["flow"]
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v, projected = forward(noisy(x, noise, t), t)
            values = dict(
                flow=((v.float() - (noise - x)) ** 2).mean(),
                alignment=-F.cosine_similarity(projected.float(), dino(image), dim=-1).mean(),
            )
            loss = values["flow"] + ALIGNMENT_WEIGHT * values["alignment"]
        optimize(opt, loss, net.parameters())
        if rank == 0:
            update_ema(ema, model, args.ema, run.step + 1)
        return values

    run.train(
        step,
        lambda: validate(ema, x_val, noise_val, inputs_val),
        lambda: run.save("ema.pt", ema=ema.state_dict(), args=vars(args), lat_stats=stats),
    )


if __name__ == "__main__":
    p = parser(__doc__, hours=160, warmup=2000)
    p.add_argument("--inpainting", action="store_true")
    p.add_argument("--init", help="ema.pt to start from")
    p.add_argument("--sources", default="vae_blocks,dit_blocks", help="block files data/NAME.npy")
    p.add_argument("--nvar", type=int, default=8, help="encoded orientation variants")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ema", type=float, default=0.9999)
    args = p.parse_args()
    main()
