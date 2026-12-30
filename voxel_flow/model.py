"""Network of the voxel-space model."""

# The residual, downsampling and transformer blocks follow the MiniMax-H3 autoencoder and transformer in diffusers
# (autoencoder_kl_minimax_h3.py, transformer_minimax_h3.py; Copyright 2025-2026 The MiniMax and HuggingFace Teams;
# Apache License 2.0, see LICENSE-APACHE). They are rewritten and changed for isotropic cubes; no MiniMax weights are
# used.

import copy
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.attention import FeedForward
from diffusers.models.embeddings import apply_rotary_emb, get_3d_rotary_pos_embed, get_timestep_embedding
from einops.layers.torch import Rearrange
from torch.utils.checkpoint import checkpoint

COND_MODES = ("concat", "bottleneck", "both")
TIME_CHANNELS, TIME_DIM = 32, 128
LATENT_NOISE_STD = 0.1
NECK_ROUTE_P = 0.5
_ROPE = {}


def init(layer, scale=1.0):
    nn.init.xavier_uniform_(layer.weight, gain=math.sqrt(scale))
    nn.init.zeros_(layer.bias)
    return layer


def zero_conv(ic, oc):
    conv = nn.Conv3d(ic, oc, 1)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


def conv3(ic, oc):
    return nn.Conv3d(ic, oc, 3, 1, 1, padding_mode="reflect")


def group_norm(c):
    return nn.GroupNorm(math.gcd(32, c), c, eps=1e-6)


def up2(ic, oc):
    shuffle = Rearrange("b (c p q r) d h w -> b c (d p) (h q) (w r)", p=2, q=2, r=2)
    return nn.Sequential(init(nn.Conv3d(ic, oc * 8, 1)), shuffle)


def masked_pool(cond, stride):
    present = (cond != 0).any(1, keepdim=True).to(cond.dtype)
    frac = F.avg_pool3d(present, stride)
    mean = F.avg_pool3d(cond, stride) / frac.clamp_min(1.0 / stride**3)
    return torch.cat([mean, frac], 1)


def rope_tables(grid, dim, n_registers, device, dtype):
    key = (grid, dim, device, dtype)
    if key not in _ROPE:
        d, h, w = grid
        with torch.inference_mode(False):
            cos, sin = get_3d_rotary_pos_embed(dim, ((0, 0), (h, w)), (h, w), d, theta=100.0, device=device)
            pad = torch.ones(n_registers, cos.shape[-1], device=device)
            _ROPE[key] = (torch.cat([cos, pad]).to(dtype), torch.cat([sin, pad * 0]).to(dtype))
    return _ROPE[key]


def rotate(x, rope):
    n = rope[0].shape[-1]
    return torch.cat([apply_rotary_emb(x[..., :n], rope), x[..., n:]], -1)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.qkv, self.proj = heads, nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)

    def forward(self, x, rope):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, -1).transpose(1, 3).unbind(2)
        q, k = (rotate(F.rms_norm(t, t.shape[-1:]), rope) for t in (q, k))
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.RMSNorm(dim, elementwise_affine=False), nn.RMSNorm(dim, elementwise_affine=False)
        self.attn = Attention(dim, heads)
        self.ffn = FeedForward(dim, mult=4, activation_fn="swiglu")
        delta = torch.zeros(6 * dim)
        delta[4 * dim :] = 0.1
        self.delta = nn.Parameter(delta)

    def forward(self, x, mod, rope):
        s1, b1, s2, b2, g1, g2 = (mod + self.delta)[:, None].chunk(6, -1)
        x = x + g1 * self.attn(self.norm1(x) * (1 + s1) + b1, rope)
        return x + g2 * self.ffn(self.norm2(x) * (1 + s2) + b2)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = group_norm(c), group_norm(c)
        self.conv1, self.conv2 = conv3(c, c), conv3(c, c)
        self.time = nn.Sequential(nn.SiLU(), init(nn.Linear(TIME_DIM, 2 * c), 1e-10))

    def forward(self, x, time):
        gamma, beta = self.time(time).view(len(x), -1, 1, 1, 1).chunk(2, 1)
        h = self.conv1(F.silu(self.norm1(x)))
        return x + self.conv2(F.silu((1 + gamma) * self.norm2(h) + beta))


class Down(nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.conv = nn.Conv3d(ic, oc, 3, 2)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1) * 3, mode="reflect"))


class H3Next(nn.Module):
    def __init__(
        self,
        target_channels,
        cond_channels,
        scalar_dim,
        cond_mode,
        cond_bottleneck_dim=8,
        stem_ch=64,
        dim=768,
        depth=16,
        heads=12,
        fine_ch=16,
    ):
        super().__init__()
        self.cond_channels, self.scalar_dim, self.cond_mode = cond_channels, scalar_dim, cond_mode
        # cond_mode 'both' in evaluation: conditioning through the input (0) or through the bottleneck (1)
        self.neck_route = 0.0
        self.concat, self.bottleneck = cond_mode in ("concat", "both"), cond_mode in ("bottleneck", "both")
        self.rope_dim = (dim // heads * 3 // 4) // 16 * 16
        w = [stem_ch * m for m in (1, 2, 4, 8)]

        def stack(c, n):
            return nn.ModuleList([ResBlock(c) for _ in range(n)])

        def stats_head():
            return nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Flatten(),
                nn.LayerNorm(w[3]),
                nn.Linear(w[3], w[3]),
                nn.SiLU(),
                nn.Linear(w[3], 32),
            )

        self.cond_mlp = nn.Sequential(
            init(nn.Linear(TIME_CHANNELS + 2 * scalar_dim, TIME_DIM)), nn.GELU(), init(nn.Linear(TIME_DIM, TIME_DIM))
        )
        self.quant = nn.Module()  # unused, but part of the released checkpoints
        self.quant.register_buffer("levels", torch.full((1, cond_bottleneck_dim, 1, 1, 1), 16.0))
        self.stem = conv3(target_channels + (cond_channels if self.concat else 0), w[0])
        self.enc = nn.ModuleList([stack(c, n) for c, n in zip(w, (0, 1, 2, 2))])
        self.down = nn.ModuleList([Down(w[i], w[i + 1]) for i in range(3)])
        self.mod_mlp = nn.Sequential(nn.SiLU(), init(nn.Linear(TIME_DIM, 6 * dim), 1e-10))
        self.to_tokens = nn.Conv3d(w[3], dim, 1)
        self.registers = nn.Parameter(torch.randn(1, 4, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm_out, self.proj_out = nn.LayerNorm(dim), init(nn.Linear(dim, w[3]))
        self.up = nn.ModuleList([nn.Identity(), up2(w[2], w[1]), up2(w[3], w[2])])
        self.dec = nn.ModuleList([nn.ModuleList(), stack(w[1], 1), stack(w[2], 1)])
        self.head_norm, self.head = group_norm(w[1]), up2(w[1], target_channels)
        self.fine = nn.Sequential(nn.Conv3d(w[0], fine_ch, 1), nn.Conv3d(fine_ch, target_channels, 1))
        if self.bottleneck:
            self.cond_skip = nn.ModuleList([zero_conv(w[3], c) for c in w])
        if self.concat:
            self.cond_pool = nn.ModuleList([zero_conv(cond_channels + 1, c) for c in w[1:]])
        self.aux = stats_head()
        if self.bottleneck:
            self.cond_stem = conv3(cond_channels, w[0])
            self.cond_enc, self.cond_down = copy.deepcopy(self.enc), copy.deepcopy(self.down)
            self.cond_proj_down = nn.Conv3d(w[3], cond_bottleneck_dim, 1)
            self.cond_proj_up = nn.Conv3d(cond_bottleneck_dim, w[3], 1)
            self.cond_extra_down = nn.Conv3d(w[3], w[3], 2, stride=2)
            self.cond_extra_up = nn.Sequential(up2(w[3], w[3]))

    def _run(self, module, *args):
        if torch.is_grad_enabled():
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    def _encode(self, stem, enc, down, x, te, cond=None):
        h, skips = stem(x), []
        for i, blocks in enumerate(enc):
            for block in blocks:
                h = self._run(block, h, te)
            skips.append(h)
            if i < len(down):
                h = self._run(down[i], h)
                if cond is not None:
                    h = h + self.cond_pool[i](masked_pool(cond, 2 ** (i + 1)))
        return skips

    def compress(self, cond):
        time = torch.ones(len(cond), TIME_DIM, device=cond.device)
        h = self._encode(self.cond_stem, self.cond_enc, self.cond_down, cond, time)[-1]
        z = self.cond_proj_down(self.cond_extra_down(h))
        if self.training:
            z = z + LATENT_NOISE_STD * torch.randn_like(z)
        elif os.environ.get("VAL_LATENT_QBITS"):
            steps = 2 ** int(os.environ["VAL_LATENT_QBITS"]) - 1
            s = z.detach().flatten(1).abs().amax(1).clamp(min=1e-6).view(-1, 1, 1, 1, 1)
            z = (torch.round((z / s + 1) / 2 * steps) / steps * 2 - 1) * s
        return self.cond_extra_up(self.cond_proj_up(z))

    def _transformer(self, h, te):
        tok = self.to_tokens(h)
        b, _, *grid = tok.shape
        tok = torch.cat([tok.flatten(2).transpose(1, 2), self.registers.expand(b, -1, -1)], 1)
        rope = rope_tables(tuple(grid), self.rope_dim, self.registers.shape[1], tok.device, tok.dtype)
        mod = self.mod_mlp(te)
        for block in self.blocks:
            tok = self._run(block, tok, mod, rope)
        tok = self.proj_out(self.norm_out(tok[:, : math.prod(grid)]))
        return tok.transpose(1, 2).reshape(b, -1, *grid)

    def forward(self, x, time, cond=None, scalar_cond=None, neck_cond=None):
        if cond is None:
            cond = x.new_zeros(len(x), self.cond_channels, *x.shape[2:])
        if neck_cond is None:
            neck_cond = cond
        if self.cond_mode == "both":
            if self.training:
                gate = (torch.rand(len(x), device=x.device) < NECK_ROUTE_P).to(x.dtype)
            else:
                gate = x.new_full((len(x),), self.neck_route)
            gate = gate.view(-1, 1, 1, 1, 1)
            cond = cond * (1.0 - gate)
        if scalar_cond is None:
            scalar_cond = x.new_zeros(len(x), 2 * self.scalar_dim)
        te = get_timestep_embedding(time.reshape(-1) * 1000.0, TIME_CHANNELS, downscale_freq_shift=0)
        te = self.cond_mlp(torch.cat([te, scalar_cond], 1))
        skips = self._encode(
            self.stem,
            self.enc,
            self.down,
            torch.cat([x, cond], 1) if self.concat else x,
            te,
            cond if self.concat else None,
        )
        h = skips[3]
        stats = self.aux(h)
        if self.bottleneck:
            c = self.compress(neck_cond)
            if self.cond_mode == "both":
                c = c * gate
            h = h + c
            skips = [
                s + F.interpolate(conv(c), size=s.shape[2:], mode="nearest") for s, conv in zip(skips, self.cond_skip)
            ]
        h = self._transformer(h, te) + skips[3]
        for i in (2, 1):
            h = self._run(self.up[i], h) + skips[i]
            for block in self.dec[i]:
                h = self._run(block, h, te)
        return self._run(self.head, F.silu(self.head_norm(h))) + self.fine(skips[0]), stats
