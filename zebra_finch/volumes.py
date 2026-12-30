"""Segments j0126 or j0256 (NF_DATASET) with NeuronFlow and the settings of the paper; options: see neuronflow.segment.

NF_RAW_MAG1, NF_RAW_MAG2, NF_FFN_TISSUE  files of downloads.fetch (cubes, tissue); j0256 needs only NF_RAW_MAG1
"""

import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from neuronflow import segment
from neuronflow.segment import box, open_h5


def read_knossos(root, prefix, lo, hi):
    out = np.zeros([b - a for a, b in zip(lo, hi)], np.uint8)
    for corner in np.ndindex(*[(b - 1) // 128 - max(a, 0) // 128 + 1 for a, b in zip(lo, hi)]):
        cube = [max(a, 0) // 128 + i for a, i in zip(lo, corner)]
        z, y, x = (f"{i:04d}" for i in cube)
        path = f"{root}/x{x}/y{y}/z{z}/{prefix}_x{x}_y{y}_z{z}.raw"
        if os.path.exists(path):
            if os.path.getsize(path) != 128**3:
                raise ValueError(f"{path}: incomplete cube")
            here, there = segment.overlap(lo, hi, [128 * i for i in cube], [128 * i + 128 for i in cube])
            out[here] = np.memmap(path, np.uint8, "r", shape=(128, 128, 128))[there]
    return out


def read_j0126(lo, hi):
    return read_knossos(os.environ["NF_RAW_MAG1"], "j0126_realigned_mag1", lo, hi)


class J0256:
    shape, voxel_size, token = (2661, 15104, 15104), (29, 11, 11), "j0251"
    prefix = "j0256_mag1"
    write_zarr = False
    # the partner voxels are outside of the network input from 144 (j0126) or 150 (j0256) on; the paper used 152
    no_repulsion = {5: 152, 8: 152}

    def __init__(self):
        self.root = os.environ.get("NF_RAW_MAG1", "")

    def read(self, lo, hi):
        return read_knossos(self.root, self.prefix, lo, hi)

    def check(self, step):
        if step == "predict":
            self.check_images(self.root, self.prefix)

    def check_images(self, root, prefix):
        if next(glob.iglob(f"{root}/x*/y*/z*/{prefix}_x*.raw"), None) is None:
            sys.exit(f"no Knossos cubes {prefix}_x*.raw in {root!r}")

    def excluded(self, lo, hi):
        return False


class J0126(J0256):
    # 10 nm instead of the true 9 nm, as the weights expect
    shape, voxel_size, token = (5700, 10913, 10664), (20, 10, 10), "j0126"
    prefix = "j0126_realigned_mag1"

    def __init__(self):
        super().__init__()
        self.root2, self.prefix2 = os.environ.get("NF_RAW_MAG2", ""), self.prefix.replace("mag1", "mag2")
        self.tissue = os.environ.get("NF_FFN_TISSUE", "")

    def check(self, step):
        super().check(step)
        if step == "work":
            self.check_images(self.root2, self.prefix2)
            assert os.path.exists(self.tissue), f"NF_FFN_TISSUE={self.tissue!r} does not exist"

    def excluded(self, lo, hi):
        grow = (12, 25, 25)
        lo2, hi2 = [a // 2 - g - 1 for a, g in zip(lo, grow)], [(b - 1) // 2 + 2 + g for b, g in zip(hi, grow)]
        image = read_knossos(self.root2, self.prefix2, lo2, hi2)
        empty = (ndimage.minimum_filter(image, (1, 3, 3)) >= 250) | (ndimage.maximum_filter(image, (1, 3, 3)) <= 5)
        empty = ndimage.maximum_filter(empty, [2 * g + 1 for g in grow])
        scale = (2, 4, 4)
        lo3, hi3 = [a // n for a, n in zip(lo, scale)], [(b - 1) // n + 1 for b, n in zip(hi, scale)]
        tissue, f = np.zeros([b - a for a, b in zip(lo3, hi3)], bool), open_h5(self.tissue)
        found = (f["myelin"][box(lo3, hi3)] >= 200) | (f["vessel"][box(lo3, hi3)] >= 200)
        tissue[box((0, 0, 0), found.shape)] = found
        return enlarged(empty, (2, 2, 2), lo2, lo, hi) | enlarged(tissue, scale, lo3, lo, hi)


def enlarged(mask, factors, origin, lo, hi):
    for axis, factor in enumerate(factors):
        mask = mask.repeat(factor, axis)
    return mask[tuple(slice(a - o * f, b - o * f) for a, b, o, f in zip(lo, hi, origin, factors))]


def inside_images(raw, lo, hi, device):
    pad = 16
    a, b = [max(0, x - pad) for x in lo], [min(n, x + pad) for n, x in zip(raw.shape, hi)]
    image = torch.from_numpy(np.ascontiguousarray(raw[tuple(slice(i, j) for i, j in zip(a, b))])).to(device)
    image = F.pad(image[None, None].float(), (0, 1) * 3, mode="replicate")
    black, white = (F.avg_pool3d((image == v).float(), 2, stride=1) == 1 for v in (0, 255))
    outside = []
    for axis in (2, 1, 0):
        outside += [a[axis] - (lo[axis] - pad), hi[axis] + pad - b[axis]]
    empty = F.pad((black | white).float(), outside, value=1.0)
    for axis in range(3):
        kernel, margin = [1, 1, 1], [0] * 6
        kernel[axis] = 30
        margin[4 - 2 * axis : 6 - 2 * axis] = 15, 14
        empty = F.max_pool3d(F.pad(empty, margin, value=1.0), kernel, stride=1)
    return empty[0, 0][tuple(slice(pad, pad + y - x) for x, y in zip(lo, hi))] < 0.5


if __name__ == "__main__":
    segment.main({"j0126": J0126, "j0256": J0256}[os.environ.get("NF_DATASET", "j0126")], __doc__)
