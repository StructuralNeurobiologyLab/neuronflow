"""MedNeXt with a time embedding, used by the voxel-space diffusion models and by voxel_flow.large_volumes.

After MedNeXt (Roy et al. 2023, https://github.com/MIC-DKFZ/MedNeXt, Apache License 2.0).
"""

import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def init(layer, scale=1.0):
    nn.init.xavier_uniform_(layer.weight, gain=math.sqrt(scale))
    nn.init.zeros_(layer.bias)
    return layer


class Block(nn.Module):
    def __init__(self, ci, co, expansion, time_dim, resample=None):
        super().__init__()
        self.resample, stride = resample, 2 if resample else 1
        conv = nn.ConvTranspose3d if resample == "up" else nn.Conv3d
        self.time = nn.Sequential(nn.GELU(), init(nn.Linear(time_dim, 2 * ci), 1e-10))
        self.conv1 = conv(ci, ci, 3, stride, 1, groups=ci)
        self.conv2, self.conv3 = nn.Conv3d(ci, expansion * ci, 1), nn.Conv3d(expansion * ci, co, 1)
        self.res_conv = conv(ci, co, 1, stride) if resample else nn.Identity()

    def forward(self, x, time):
        gamma, beta = self.time(time).view(len(x), -1, 1, 1, 1).chunk(2, 1)
        h = (1 + gamma) * F.group_norm(self.conv1(x), x.shape[1]) + beta
        h = self.res_conv(x) + self.conv3(F.gelu(self.conv2(h)))
        return F.pad(h, (1, 0) * 3) if self.resample == "up" else h


class MedNeXt(nn.Module):
    def __init__(self, c_in, c_out, width=32, depths=(2,) * 5, expansions=(2,) * 5, scalars=0, latent_channels=0):
        super().__init__()
        widths, time_dim = [width * 2**i for i in range(5)], 4 * width

        def stack(i):
            return nn.ModuleList([Block(widths[i], widths[i], expansions[i], time_dim) for _ in range(depths[i])])

        self.register_buffer("inv_freq", torch.exp(torch.arange(0, width, 2) * (-math.log(10000) / width)))
        self.time_mlp = nn.Sequential(
            init(nn.Linear(width + scalars, time_dim)), nn.GELU(), init(nn.Linear(time_dim, time_dim))
        )
        self.stem = nn.Conv3d(c_in, width, 1)
        self.enc_block, self.dec_block = (nn.ModuleList([stack(i) for i in range(4)]) for _ in range(2))
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        for a, b, e in zip(widths, widths[1:], expansions):
            self.down.append(Block(a, b, e, time_dim, "down"))
            self.up.append(Block(b, a, e, time_dim, "up"))
        self.bottleneck = stack(4)
        self.out = nn.ConvTranspose3d(width, c_out, 1)
        if latent_channels:
            self.cond_proj_up = nn.Conv3d(latent_channels, widths[4], 1)

    def forward(self, x, t, scalars=None, latent=None):
        def run(block, h):
            return checkpoint(block, h, time, use_reentrant=False) if torch.is_grad_enabled() else block(h, time)

        angles = 1000 * t[:, None] * self.inv_freq
        time = torch.cat([angles.sin(), angles.cos()] + ([] if scalars is None else [scalars]), 1)
        time, skips, h = self.time_mlp(time), [], self.stem(x)
        for blocks, down in zip(self.enc_block, self.down):
            for block in blocks:
                h = run(block, h)
            skips.append(h)
            h = run(down, h)
        if latent is not None:
            h = h + self.cond_proj_up(latent)
        for block in self.bottleneck:
            h = run(block, h)
        for blocks, up in zip(reversed(self.dec_block), reversed(self.up)):
            h = run(up, h) + skips.pop()
            for block in blocks:
                h = run(block, h)
        return self.out(h)


def load(net, path):
    weights = {}
    for name, w in torch.load(path, map_location="cpu", mmap=True)["state_dict"].items():
        name = re.sub(r"^((engine|diffusion)\.)?model\.(_orig_mod\.)?(time_emb_layer\.)?", "", name)
        name = re.sub(r"^time\.(0\.)?(?=inv_freq)", "", name)
        name = re.sub(r"^time\.(\d)", lambda m: f"time_mlp.{int(m[1]) - 1}", name)
        name = re.sub(r"^(enc_block|dec_block|down|up)_(\d)", r"\1.\2", name)
        weights[name.replace("modules_list.", "").replace("out_0.conv_out.0", "out")] = w
    net.load_state_dict({name: weights[name] for name in net.state_dict()})
    return net.cuda().eval()
