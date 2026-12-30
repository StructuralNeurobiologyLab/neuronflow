"""Generates images from noise (samples), or fills missing sections of a volume (sections)."""

import argparse
import functools

import numpy as np
import torch

from neuronflow.model import NeuronFlow, Transformer, latent_stats, load_autoencoder, run_path, to_unit
from neuronflow.segment import open_image

DEPTH, WIDTH, OVERLAP = 128, 256, 64
SHIFT = 3.0


def integrate(velocity, n, generator, steps=50):
    x = torch.randn((n, 16, 32, 32, 32), generator=generator, device="cuda")
    s = torch.linspace(1, 0, steps + 1, device="cuda")
    times = SHIFT * s / (1 + (SHIFT - 1) * s)
    for t, t_next in zip(times[:-1], times[1:]):
        x = x + (t_next - t) * velocity(x, t.expand(n)).float()
    return x


class Generator:
    """Images of 128 x 256 x 256 voxels from a NeuronFlow or a j0126-only checkpoint."""

    def __init__(self, ckpt, dataset=None, voxel_size=None, seed=0):
        self.random = torch.Generator("cuda").manual_seed(seed)
        state = torch.load(run_path(ckpt), map_location="cpu", mmap=True)
        if "g.0.weight" in state["ema"]:
            model = NeuronFlow(ckpt)
            self.autoencoder, self.mean, self.std = model.autoencoder, model.mean, model.std
            self.transformer = functools.partial(model.net.dit, extra=model.embed(dataset, voxel_size))
            self.nothing_given = torch.zeros(1, 2, DEPTH, WIDTH, WIDTH, device="cuda", dtype=torch.bfloat16)
            self.nothing_given[:, 1] = 1
        else:
            self.transformer, self.nothing_given = Transformer(), None
            self.transformer.load_state_dict(state["ema"])
            self.transformer.cuda().eval()
            self.autoencoder = load_autoencoder("runs/vae3d_gan/vae_ema.pt", "cuda")
            self.mean, self.std = latent_stats(state["lat_stats"], "cuda")

    @torch.no_grad()
    def __call__(self, n=1, cond=None, steps=50):
        cond = self.nothing_given if cond is None else cond
        velocity = self.transformer
        if cond is not None:
            velocity = functools.partial(velocity, cond=cond.expand(n, -1, -1, -1, -1))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            latents = integrate(velocity, n, self.random, steps) * self.std + self.mean
            images = torch.cat([self.autoencoder.dec(x[None]).float() for x in latents])
        return (images[:, 0].clamp(-1, 1) + 1) * 127.5


def samples(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    generate = Generator(args.ckpt, args.dataset, args.voxel_size, args.seed)
    sections = [s for i in range(0, args.n, 4) for s in generate(min(4, args.n - i))[:, DEPTH // 2].cpu().numpy()]
    rows = -(-args.n // 4)
    fig, axes = plt.subplots(rows, 4, figsize=(13, 3.3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, section in zip(axes.flat, sections):
        ax.imshow(section, cmap="gray", vmin=0, vmax=255)
    fig.suptitle(f"{args.ckpt}: middle xy section (256 x 256 voxels) of {args.n} samples, seed {args.seed}")
    fig.savefig(args.out, bbox_inches="tight")


def starts(size):
    return [*range(0, size - WIDTH, WIDTH - OVERLAP), size - WIDTH]


def sections(args):
    image = np.array(open_image(args.volume))
    fits = all(np.array(image.shape) >= (DEPTH, WIDTH, WIDTH))
    assert image.dtype == np.uint8 and fits, f"{image.dtype} {image.shape}"
    numbers = np.unique([int(z) for z in args.missing.split(",")])
    assert 0 <= numbers[0] and numbers[-1] < len(image), f"sections outside of 0 to {len(image) - 1}"
    missing = torch.from_numpy(np.isin(np.arange(len(image)), numbers)).float().cuda()
    generate = Generator(args.ckpt, args.dataset, args.voxel_size, args.seed)
    ramp = np.minimum(np.arange(WIDTH) + 0.5, WIDTH - 0.5 - np.arange(WIDTH)).clip(max=OVERLAP)
    weight = np.outer(ramp, ramp)
    for gap in np.split(numbers, np.flatnonzero(np.diff(numbers) > 1) + 1):
        z = int(np.clip((gap[0] + gap[-1] + 1) // 2 - DEPTH // 2, 0, len(image) - DEPTH))
        mask = missing[z : z + DEPTH, None, None].expand(1, 1, -1, WIDTH, WIDTH)
        total, norm = np.zeros((len(gap), *image.shape[1:])), np.zeros(image.shape[1:])
        for y in starts(image.shape[1]):
            for x in starts(image.shape[2]):
                tile = slice(y, y + WIDTH), slice(x, x + WIDTH)
                given = to_unit(torch.from_numpy(image[(slice(z, z + DEPTH), *tile)]).cuda()[None]) * (1 - mask)
                filled = generate(cond=torch.cat([given, mask], 1).to(torch.bfloat16))[0].cpu().numpy()
                total[(slice(None), *tile)] += weight * filled[gap - z]
                norm[tile] += weight
        image[gap] = (total / norm).round()
        print(f"sections {gap[0]} to {gap[-1]} filled", flush=True)
    np.save(args.out, image)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("samples", "sections"))
    p.add_argument("out")
    p.add_argument("--ckpt", default="runs/multi_aff/ema.pt")
    p.add_argument("--dataset", help="data set that the images resemble, e.g. h01 (default: none)")
    p.add_argument(
        "--voxel_size",
        type=lambda s: [float(v) for v in s.split(",")],
        help="nm; z,y,x; needed for all models but dit3d_main",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=8, help="samples: number of cubes")
    p.add_argument("--volume", help="sections: the images")
    p.add_argument("--missing", help="sections: numbers of the missing sections")
    args = p.parse_args()
    if args.mode == "sections" and not (args.volume and args.missing and args.voxel_size):
        p.error("sections needs --volume, --missing and --voxel_size")
    if not args.voxel_size and "dit3d_main" not in args.ckpt:
        p.error("--voxel_size is missing")
    {"samples": samples, "sections": sections}[args.mode](args)
