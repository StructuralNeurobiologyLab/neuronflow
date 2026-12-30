"""NeuronFlow: a diffusion transformer in the latent space of an autoencoder, with segmentation heads. (z, y, x), nm."""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

DATASETS = ["h01", "microns", "hemibrain", "j0126", "j0251", "liconn"]
FEATURE_BLOCKS = (8, 17, 26, 35)
LONG_RANGE = [("x", 80), ("x", 240), ("x", 640), ("y", 80), ("y", 240), ("y", 640), ("z", 120), ("z", 400)]  # nm
N_AFFINITIES = 3 + len(LONG_RANGE)


def run_path(path):
    return os.path.join(os.environ.get("NF_ROOT", "."), path.removeprefix("../").removeprefix("./"))


def offsets(voxel_size):
    out = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    for axis, nm in LONG_RANGE:
        i = "zyx".index(axis)
        out.append(tuple(max(2, int(round(nm / voxel_size[i]))) if j == i else 0 for j in range(3)))
    return out


class ChannelNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, c, 1, 1, 1))

    def forward(self, x):
        return F.normalize(x, dim=1) * (x.shape[1] ** 0.5) * self.g


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.n1, self.c1 = ChannelNorm(c_in), nn.Conv3d(c_in, c_out, 3, padding=1)
        self.n2, self.c2 = ChannelNorm(c_out), nn.Conv3d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv3d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        return self.skip(x) + self.c2(F.silu(self.n2(h)))


class Resample(nn.Module):
    def __init__(self, c, z_factor, up):
        super().__init__()
        self.factor, self.up = (z_factor, 2, 2), up
        self.conv = nn.Conv3d(c, c, 3, stride=1 if up else self.factor, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=self.factor, mode="nearest") if self.up else x)


class Coder(nn.Module):
    def __init__(self, c_in, c_out, ch, n_blocks, decoder):
        super().__init__()
        widths, z_factors = [ch, 2 * ch, 4 * ch, 4 * ch], (1, 2, 2)
        c = widths[-1] if decoder else ch
        self.inp = nn.Conv3d(c_in, c, 3, padding=1)
        layers = [ResBlock(c, c), ResBlock(c, c)] if decoder else []
        for level in (3, 2, 1, 0) if decoder else (0, 1, 2, 3):
            for _ in range(n_blocks):
                layers.append(ResBlock(c, widths[level]))
                c = widths[level]
            if level != (0 if decoder else 3):
                layers.append(Resample(c, z_factors[level - 1 if decoder else level], up=decoder))
        layers += [] if decoder else [ResBlock(c, c), ResBlock(c, c)]
        self.body = nn.Sequential(*layers)
        self.out_n, self.out = ChannelNorm(c), nn.Conv3d(c, c_out, 3, padding=1)

    def forward(self, x):
        return self.out(F.silu(self.out_n(self.body(self.inp(x)))))


class Autoencoder(nn.Module):
    def __init__(self, ch=96):
        super().__init__()
        self.enc, self.dec = Coder(1, 32, ch, 2, decoder=False), Coder(16, 1, ch, 3, decoder=True)

    def encode(self, x):
        mean, log_variance = self.enc(x).chunk(2, 1)
        return mean, log_variance.clamp(-30, 20)

    def forward(self, x):
        mean, log_variance = self.encode(x)
        return self.dec(mean + torch.randn_like(mean) * (0.5 * log_variance).exp()), mean, log_variance


def load_autoencoder(path, device):
    state = torch.load(run_path(path), map_location="cpu")
    net = Autoencoder(state.get("ch", 96))
    net.load_state_dict(state["ema"])
    return net.to(device).eval()


# Transformer in the design of Wan 2.1 (https://github.com/Wan-Video/Wan2.1, Apache License 2.0)


def rope_tables(size, head_dim):
    dims = [head_dim - 4 * (head_dim // 6), 2 * (head_dim // 6), 2 * (head_dim // 6)]
    positions = torch.cartesian_prod(*[torch.arange(size, dtype=torch.float64)] * 3)
    angles = [
        positions[:, i : i + 1] * (1.0 / 10000.0 ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
        for i, d in enumerate(dims)
    ]
    angles = torch.cat(angles * 2, -1)
    return angles.cos().float(), angles.sin().float()


def apply_rope(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


def time_embedding(t):
    frequencies = torch.exp(-math.log(10000) * torch.arange(128, device=t.device, dtype=torch.float32) / 128)
    angles = (t.float() * 1000)[:, None] * frequencies[None]
    return torch.cat([angles.cos(), angles.sin()], -1)


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, hidden = heads, 8960
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.qn, self.kn = nn.RMSNorm(dim // heads, eps=1e-6), nn.RMSNorm(dim // heads, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))
        self.mod = nn.Parameter(torch.zeros(1, 6, dim))

    def forward(self, x, time, cos, sin):
        shift1, scale1, gate1, shift2, scale2, gate2 = (self.mod + time)[:, :, None].unbind(1)
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x) * (1 + scale1) + shift1).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(self.qn(q), cos, sin).to(v.dtype), apply_rope(self.kn(k), cos, sin).to(v.dtype)
        x = x + gate1 * self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2)


class Transformer(nn.Module):
    def __init__(self, dim=1536, depth=35, act_ckpt=False, inpainting=False):
        super().__init__()
        self.dim, self.act_ckpt = dim, act_ckpt
        self.embed = nn.Conv3d(16, dim, 2, stride=2)
        self.t_mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.t_proj = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.blocks = nn.ModuleList([Block(dim, heads=12) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mod_out = nn.Parameter(torch.zeros(1, 2, dim))
        self.out = nn.Linear(dim, 2**3 * 16)
        for name, table in zip(("cos", "sin"), rope_tables(16, dim // 12)):
            self.register_buffer(name, table, persistent=False)
        self.reset_parameters()
        self.cond_embed = nn.Conv3d(2, dim, (8, 16, 16), stride=(8, 16, 16)) if inpainting else None
        if inpainting:
            zero(self.cond_embed)

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.embed.weight.view(self.dim, -1))
        nn.init.zeros_(self.embed.bias)
        for layer in (self.t_mlp[0], self.t_mlp[2]):
            nn.init.normal_(layer.weight, std=0.02)
        zero(self.t_proj[1])
        zero(self.out)

    def forward(self, x, t, cond=None, extra=None, features=()):
        h = self.embed(x)
        if cond is not None:
            h = h + self.cond_embed(cond)
        h, kept = h.flatten(2).transpose(1, 2), {}
        time = self.t_mlp(time_embedding(t).to(h.dtype))
        if extra is not None:
            time = time + extra.to(time.dtype)
        modulation, cos, sin = self.t_proj(time).view(-1, 6, self.dim), self.cos.to(h.dtype), self.sin.to(h.dtype)
        for i, block in enumerate(self.blocks, start=1):
            if self.act_ckpt and self.training:
                h = checkpoint(block, h, modulation, cos, sin, use_reentrant=False)
            else:
                h = block(h, modulation, cos, sin)
            if i in features:
                kept[i] = h
        shift, scale = (self.mod_out + time[:, None])[:, :, None].unbind(1)
        h = self.out(self.norm_out(h) * (1 + scale) + shift).view(-1, 16, 16, 16, 16, 2, 2, 2)
        h = h.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(-1, 16, 32, 32, 32)
        return (h, kept) if features else h


def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)


def conv(c_in, c_out, stride=None):
    layer = nn.Conv3d(c_in, c_out, stride, stride) if stride else nn.Conv3d(c_in, c_out, 3, padding=1)
    return nn.Sequential(layer, nn.GroupNorm(8, c_out), nn.SiLU())


def upsample(block, h, scale, skip):
    return block(torch.cat([F.interpolate(h, scale_factor=scale, mode="trilinear"), skip], 1))


class Head(nn.Module):
    def __init__(self, dim=1536, n_out=N_AFFINITIES):
        super().__init__()

        def double(c_in, c_out, stride=None):
            return nn.Sequential(conv(c_in, c_out, stride), conv(c_out, c_out))

        width = len(FEATURE_BLOCKS) * dim
        self.e0, self.e1 = double(1, 24), double(24, 48, (2, 2, 2))
        self.e2, self.e3 = double(48, 96, (1, 2, 2)), double(96, 192, (2, 2, 2))
        self.tok = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 384))
        self.d3, self.d2 = double(384 + 192, 192), double(192 + 96, 96)
        self.d1, self.d0 = double(96 + 48, 48), double(48 + 24, 24)
        self.out = nn.Conv3d(24, n_out, 1)
        self.act_ckpt = False

    def forward(self, features, image):
        def run(f, *args):
            saving = self.act_ckpt and torch.is_grad_enabled()
            return checkpoint(f, *args, use_reentrant=False) if saving else f(*args)

        x0 = run(self.e0, image)
        x1 = run(self.e1, x0)
        x2 = run(self.e2, x1)
        x3 = run(self.e3, x2)
        h = self.tok(torch.cat([features[k] for k in FEATURE_BLOCKS], -1)).transpose(1, 2).reshape(-1, 384, 16, 16, 16)
        for block, scale, skip in (
            (self.d3, (2, 2, 2), x3),
            (self.d2, (2, 2, 2), x2),
            (self.d1, (1, 2, 2), x1),
            (self.d0, (2, 2, 2), x0),
        ):
            h = run(upsample, block, h, scale, skip)
        return run(self.out, h)


class Net(nn.Module):
    def __init__(self, organelles=False, act_ckpt=False):
        super().__init__()
        self.dit = Transformer(act_ckpt=act_ckpt, inpainting=True)
        dim = self.dit.dim
        self.g = nn.Sequential(nn.Linear(len(DATASETS) + 5, 256), nn.SiLU(), nn.Linear(256, dim))
        zero(self.g[2])
        self.aff = Head(dim)
        self.idp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 512), nn.SiLU(), nn.Linear(512, 128))
        if organelles:
            self.org = Head(dim, n_out=20)

    def forward(self, x, t, cond, source, image, n_aff, n_org=0):
        velocity, features = self.dit(x, t, cond=cond, extra=self.g(source), features=FEATURE_BLOCKS)
        features = {k: f[len(x) - n_aff - n_org :] for k, f in features.items()}
        aff = self.aff({k: f[:n_aff] for k, f in features.items()}, image[:n_aff])
        identity = self.idp(features[8][:n_aff])
        org = self.org({k: f[n_aff:] for k, f in features.items()}, image[n_aff:]) if n_org else None
        return velocity, aff, identity, org


def source_vector(dataset, voxel_size, drop=0.0):
    n, k = len(dataset), len(DATASETS)
    known = torch.ones(n, 1, device=dataset.device)
    if drop:
        dataset = torch.where(torch.rand(n, device=dataset.device) < drop, k, dataset)
        known = (torch.rand(n, 1, device=dataset.device) >= drop).float()
    one_hot = F.one_hot(dataset, k + 1)[:, :k].float()
    size = torch.where(known > 0, torch.log2(voxel_size) - 4, 0.0)
    return torch.cat([one_hot, size, torch.zeros_like(known), known], 1)


def to_unit(image):
    return image[:, None].float() / 127.5 - 1


def latent_stats(stats, device):
    return [torch.tensor(stats[k], device=device).view(1, -1, 1, 1, 1) for k in ("mean", "std")]


class NeuronFlow:
    """predict: images (n, 128, 256, 256; uint8) to affinities, or to organelles with head='org'."""

    def __init__(self, ckpt="runs/multi_aff/ema.pt", device="cuda", head="aff"):
        state = torch.load(run_path(ckpt), map_location="cpu")
        self.device, self.head, self.t = torch.device(device), head, state["args"]["t_seg"]
        net = Net(organelles=head == "org")
        net.load_state_dict(state["ema"])
        self.net = net.to(device).eval().requires_grad_(False)
        self.autoencoder = load_autoencoder(state["lat_stats"]["vae"], device)
        self.mean, self.std = latent_stats(state["lat_stats"], device)

    @torch.no_grad()
    def embed(self, dataset, voxel_size):
        index = torch.tensor([DATASETS.index(dataset) if dataset else len(DATASETS)], device=self.device)
        return self.net.g(source_vector(index, torch.tensor([voxel_size], device=self.device, dtype=torch.float32)))

    @torch.no_grad()
    def predict(self, image, embedding):
        x = to_unit(torch.from_numpy(image).to(self.device))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            latent = (self.autoencoder.enc(x)[:, :16].float() - self.mean) / self.std
            cond = torch.cat([x, torch.zeros_like(x)], 1).to(torch.bfloat16)
            t = torch.full((len(x),), self.t, device=self.device)
            _, features = self.net.dit(
                latent, t, cond=cond, extra=embedding.expand(len(x), -1), features=FEATURE_BLOCKS
            )
            return torch.sigmoid(getattr(self.net, self.head)(features, x).float())
