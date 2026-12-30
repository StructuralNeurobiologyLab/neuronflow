"""Autoencoder: from scratch (rec), its decoder with a discriminator (gan), or fine-tuned on six data sets (multi)."""

import copy

import lpips
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm

from neuronflow.model import DATASETS, Autoencoder, load_autoencoder, run_path, to_unit
from training.blocks import DATA, LEVEL_P, LEVELS, MULTI, block_info, held_out_crops, open_blocks
from training.run import Run, init_distributed, optimize, parser

CROP = 32, 128, 128  # z, y, x
EARLIER = "runs/vae3d_rec/vae_ema.pt"  # multi: keeps the latents close to those of this autoencoder


def random_crop(name, folder, rng):
    blocks, n = open_blocks(name, folder), block_info(name, folder)["n"]
    index = [rng.integers(n)] + [rng.integers(0, size - m + 1) for size, m in zip(blocks.shape[1:], CROP)]
    crop = np.asarray(blocks[(index[0], *(slice(o, o + m) for o, m in zip(index[1:], CROP)))])
    for axis in range(3):
        if rng.random() < 0.5:
            crop = np.flip(crop, axis)
    if rng.random() < 0.5:
        crop = crop.transpose(0, 2, 1)
    return torch.from_numpy(np.ascontiguousarray(crop))


class PlaneLPIPS:
    def __init__(self, dev):
        self.net = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval().requires_grad_(False)

    def __call__(self, y, x, n_planes):
        planes = [torch.randint(0, size, (n_planes,), device=x.device) for size in x.shape[2:]]
        return torch.stack(
            [
                self.net(*(v.index_select(axis, i).movedim(axis, 1).flatten(0, 1) for v in (y.clamp(-1, 1), x))).mean()
                for axis, i in zip((2, 3, 4), planes)
            ]
        ).mean()


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c_in = [], 1
        for c, stride in ((32, 1), (64, (1, 2, 2)), (128, 2), (256, 2), (256, 1)):
            layers += [spectral_norm(nn.Conv3d(c_in, c, (3, 4, 4), stride, 1)), nn.LeakyReLU(0.2)]
            c_in = c
        self.net = nn.Sequential(*layers, nn.Conv3d(c_in, 1, 3, 1, 1))

    def loss(self, x, target):
        return ((self.net(x.clamp(-1, 1)).float() - target) ** 2).mean()

    def generator_loss(self, y):
        self.requires_grad_(False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = self.loss(y, 1)
        self.requires_grad_(True)
        return loss

    def optimize(self, opt, x, y):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = 0.5 * (self.loss(x, 1) + self.loss(y.detach(), 0))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for q in self.parameters():
            torch.distributed.all_reduce(q.grad)
            q.grad /= torch.distributed.get_world_size()
        opt.step()
        return loss


@torch.no_grad()
def validate(vae, x_val, perceptual, old=None, old_variance=None):
    out = {}
    for name, x in x_val.items():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mean = torch.cat([vae.enc(v)[:, :16].float() for v in x.split(1)])
            y = torch.cat([vae.dec(m).float().clamp(-1, 1) for m in mean.split(1)])
            old_mean = torch.cat([old(v)[:, :16].float() for v in x.split(1)]) if old else None
        distance = np.mean([float(perceptual(a, b, 8)) for a, b in zip(y.split(1), x.split(1))])
        psnr = float(10 * torch.log10(4 / ((y - x) ** 2).mean()))
        out[name] = dict(psnr=round(psnr, 2), lpips=round(float(distance), 4))
        if old:
            out[name]["drift"] = round(float(((mean - old_mean) ** 2).mean() / old_variance), 4)
    return out


def main():
    rank, world, dev = init_distributed()
    torch.backends.cudnn.benchmark = True
    multi = args.stage == "multi"
    gan = args.stage != "rec" and args.gan_w > 0
    rng = np.random.default_rng(1000 + rank)
    p_dataset = np.array([1.5 if d == "liconn" else 1.0 for d in DATASETS])
    p_dataset /= p_dataset.sum()

    def draw_crop():
        if not multi:
            return random_crop("vae_blocks", DATA, rng)
        dataset = DATASETS[rng.choice(len(DATASETS), p=p_dataset)]
        return random_crop(f"{dataset}_train_L{rng.choice(LEVELS, p=LEVEL_P)}", MULTI, rng)

    vae = Autoencoder().to(dev) if args.stage == "rec" else load_autoencoder(args.init, dev).train()
    ema = trained = vae
    old = old_variance = None
    groups = [dict(params=vae.parameters())]
    betas = (0.5, 0.999)
    if args.stage == "rec":
        ema = copy.deepcopy(vae).eval().requires_grad_(False)
        betas = (0.9, 0.99)
    if args.stage == "gan":
        vae.enc.eval().requires_grad_(False)
        trained = vae.dec
        groups = [dict(params=vae.dec.parameters())]
    if multi:
        groups = [dict(params=vae.enc.parameters(), lr=1e-5), dict(params=vae.dec.parameters())]
        old = load_autoencoder(EARLIER, dev).enc.requires_grad_(False)
        old_std = torch.load(run_path(EARLIER), map_location="cpu")["lat_std"]
        old_variance = float(old_std.float().pow(2).mean())
        x_val = {
            d: torch.from_numpy(open_blocks(f"{d}_val_L1", MULTI)[:3, 96:160, 192:320, 192:320].copy())
            for d in DATASETS
        }
    else:
        x_val = {"j0126": held_out_crops((64, 128, 128), 6)}
    x_val = {d: to_unit(x.to(dev)) for d, x in x_val.items()}
    perceptual = PlaneLPIPS(dev)
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=betas, weight_decay=0.0)
    state = dict(vae=vae, opt=opt) if ema is vae else dict(vae=vae, ema=ema, opt=opt)
    if gan:
        state["disc"] = disc = Discriminator().to(dev).train()
        state["dopt"] = d_opt = torch.optim.AdamW(disc.parameters(), lr=args.lr, betas=(0.5, 0.999), weight_decay=0.0)
        if multi:
            disc.load_state_dict(torch.load(run_path("runs/vae3d_gan/disc.pt"), map_location="cpu")["disc"])
    run = Run(args, dev, state)
    first_step = args.d_warmup if gan else 0
    forward = torch.compile(torch.nn.parallel.DistributedDataParallel(trained, device_ids=[dev.index]))

    def step():
        x = to_unit(torch.stack([draw_crop() for _ in range(4)]).to(dev))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.stage == "gan":
                with torch.no_grad():
                    mean, log_variance = vae.encode(x)
                    z = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
                y = forward(z)
            else:
                y, mean, log_variance = forward(x)
            old_mean = old(x)[:, :16].float() if multi else None
        y, mean, log_variance = y.float(), mean.float(), log_variance.float()
        values = dict(
            l1=(y - x).abs().mean(),
            lpips=perceptual(y, x, 4),
            kl=0.5 * (mean**2 + log_variance.exp() - 1 - log_variance).mean(),
        )
        loss = values["l1"] + 0.3 * values["lpips"] + 1e-6 * values["kl"]
        if multi:
            values["anchor"] = ((mean - old_mean) ** 2).mean() / old_variance
            loss = loss + 0.3 * values["anchor"]
        if run.step >= first_step:
            optimize(opt, loss + args.gan_w * disc.generator_loss(y) if gan else loss, trained.parameters())
        if gan:
            values["discriminator"] = disc.optimize(d_opt, x, y)
        if ema is not vae:
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(vae.parameters()), 1 - args.ema)
        return values

    def export():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            latents = torch.cat([ema.enc(x)[:, :16].float() for x in torch.cat(list(x_val.values())).split(1)])
        run.save("vae_ema.pt", ema=ema.state_dict(), ch=96, lat_std=latents.std((0, 2, 3, 4)).cpu())

    def scores():
        return validate(ema, x_val, perceptual, old, old_variance)

    if multi and rank == 0:
        run.say(f"step {run.step} held-out: {scores()}")
    run.train(step, scores, export)


if __name__ == "__main__":
    p = parser(__doc__, hours=24, warmup=1000, val_every=1000)
    p.add_argument("--stage", required=True, choices=("rec", "gan", "multi"))
    p.add_argument("--init", help="gan, multi: autoencoder to start from (vae_ema.pt)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ema", type=float, default=0.999, help="rec: decay of the averaged weights")
    p.add_argument("--gan_w", type=float, default=0.02, help="gan, multi: weight of the adversarial loss")
    p.add_argument("--d_warmup", type=int, default=500, help="steps in which only the discriminator is trained")
    args = p.parse_args()
    main()
