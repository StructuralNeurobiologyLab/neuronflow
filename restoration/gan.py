"""Generator of the conditional GAN for missing sections: a 3D U-Net that corrects the linear interpolation."""

import torch
import torch.nn as nn

from neuronflow.model import run_path

WIDTHS = 32, 64, 128, 256


def block(i, o, stride=1):
    layers = []
    for channels, s in ((i, stride), (o, 1)):
        layers += [nn.Conv3d(channels, o, 3, s, 1), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.2, True)]
    return nn.Sequential(*layers)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        pairs = list(zip(WIDTHS, WIDTHS[1:]))
        self.e = nn.ModuleList([block(1, WIDTHS[0])] + [block(a, b, 2) for a, b in pairs])
        self.u = nn.ModuleList([nn.ConvTranspose3d(b, a, 2, 2) for a, b in reversed(pairs)])
        self.d = nn.ModuleList([block(2 * a, a) for a, _ in reversed(pairs)])
        self.o = nn.Conv3d(WIDTHS[0], 1, 1)

    def forward(self, x):
        skips, h = [], x
        for encode in self.e:
            h = encode(h)
            skips.append(h)
        for up, decode, skip in zip(self.u, self.d, skips[-2::-1]):
            h = decode(torch.cat([up(h), skip], 1))
        return x + 0.5 * torch.tanh(self.o(h))


def load():
    net = Generator()
    net.load_state_dict(torch.load(run_path("gan/missing_sections.pt"), map_location="cpu")["state_dict"])
    return net.cuda().eval()
