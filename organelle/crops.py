"""Organelle crops and their loss."""

import cc3d
import numpy as np
import torch
import torch.nn.functional as F

from neuronflow.model import run_path
from training.blocks import MULTI, block_info, draw_crop, open_blocks, read_crop, read_latent
from training.final import balanced_bce, dataset_index, one_segment, pair
from training.run import worker_rng

# annotated (mitochondria, ER, Golgi, vesicles, clefts), folder of the images (None: --org_dir), blocks, labels, objects
SOURCES = {
    "j0251": ((1, 1, 1, 1, 1), MULTI, "j0251", "org", "orgmito"),
    "hemibrain": ((1, 0, 0, 0, 0), MULTI, "hemibrain", "mito", None),
    "microns": ((0, 0, 0, 0, 1), MULTI, "microns", "syn", None),
    "mitoem": ((1, 0, 0, 0, 0), None, "mitoem", "mito", None),
    "cellmap": ((1, 1, 1, 0, 0), None, "cellmap", "org", "orgmito"),
    "j0251h": ((1, 1, 1, 1, 1), None, "j0251gt", "org", "orgmito"),
}
VOXEL_SIZE = {"mitoem": (30, 8, 8), "cellmap": (8, 8, 8)}


def add_args(p):
    p.add_argument(
        "--org_dir",
        default=run_path("organelle"),
        help="labels <data set>_train_L1_{org,orgmito,mito,syn}.npy; own blocks and latents",
    )


class Crops(torch.utils.data.IterableDataset):
    def __init__(self, args, latents=True):
        self.args, self.latents = args, latents

    def __iter__(self):
        rng, org_dir = worker_rng(777), self.args.org_dir
        while True:
            source = list(SOURCES)[rng.integers(len(SOURCES))]
            annotated, folder, name, labels, instances = SOURCES[source]
            folder, name = folder or org_dir, f"{name}_train_L1"
            i, v, cells, voxels = draw_crop(rng, len(open_blocks(f"{name}_{labels}", org_dir)), self.args.nvar)
            label = read_crop(f"{name}_{labels}", org_dir, i, v, voxels).astype(np.int32)
            if source in ("hemibrain", "microns"):
                if one_segment(read_crop(f"{name}_seg", MULTI, i, v, voxels).astype(np.int64)):
                    continue
            objects = np.zeros((5, *label.shape), np.int32)
            if instances:
                if (label != 255).mean() < 0.05:
                    continue
                classes = label
                objects[0] = read_crop(f"{name}_{instances}", org_dir, i, v, voxels)
                for c in range(1, 5):
                    objects[c] = cc3d.connected_components((label == c + 1).astype(np.uint8), connectivity=26)
            else:
                c = annotated.index(1)
                classes = np.where(label > 0, c + 1, 0).astype(np.int32)
                objects[c] = label
            dataset = "j0251" if source == "j0251h" else source
            voxel_size = VOXEL_SIZE.get(source) or block_info(f"{dataset}_train_L1", MULTI)["resolution_nm_zyx"]
            latent = read_latent(name, folder, i, v, cells) if self.latents else 0
            yield (
                latent,
                read_crop(name, folder, i, v, voxels),
                dataset_index(dataset),
                np.array(voxel_size, np.float32),
                classes,
                objects,
                np.array(annotated),
            )


def loss(logits, classes, objects, annotated):
    total = 0.0
    for b in range(len(classes)):
        valid, present = classes[b] != 255, [c for c in range(5) if annotated[b, c]]
        for c in present:
            fg, s = (classes[b] == c + 1) & valid, logits[b, c].float()
            bce, p = F.binary_cross_entropy_with_logits(s, fg.float(), reduction="none"), torch.sigmoid(s) * valid
            dice = 1 - (2 * (p * fg).sum() + 1) / (p.sum() + fg.sum() + 1)
            total = total + 0.5 * ((bce * valid).sum() / valid.sum().clamp(min=1) + dice) / 5
        for c in present:
            for k, offset in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
                (a, b2), (va, vb) = pair(objects[b, c], offset), pair(valid, offset)
                s = pair(logits[b, 5 + 3 * c + k], offset)[0].float()
                total = total + balanced_bce(s, (a == b2) & (a > 0), va & vb)[0] / 3 * (2 / 5)
    return total / len(classes)
