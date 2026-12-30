"""Trains the low-resolution (every 4th voxel) or the high-resolution diffusion model on images with a segmentation."""

import argparse
import os

import numpy as np
import pytorch_lightning as pl
import torch
from prodigyopt import Prodigy
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from voxel_diffusion import diffusion
from voxel_flow.data import open_array, read


class Crops(torch.utils.data.Dataset):
    def __init__(self, path, size, stride, n):
        self.path, self.size, self.stride, self.n = path, size, stride, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        image, seg = open_array(self.path, "img"), open_array(self.path, "seg")
        extent = self.size * self.stride
        corner = [np.random.randint(n - extent + 1) for n in seg.shape[:3]]
        box = tuple(slice(c, c + extent) for c in corner)
        image, seg = (read(a, box)[:: self.stride, :: self.stride, :: self.stride] for a in (image, seg))
        return image[None].astype(np.float32) / 255, diffusion.segmentation_features(seg).astype(np.float32)


class Model(pl.LightningModule):
    def __init__(self, high, drop, weight_decay):
        super().__init__()
        self.high, self.drop, self.weight_decay, self.model = high, drop, weight_decay, diffusion.network(high)

    def step(self, batch, drop_seg, drop_coarse, drop_both):
        image, cond = batch

        def keep(p):
            return torch.rand(len(image), 1, 1, 1, 1, device=self.device) >= p

        both = keep(drop_both)
        cond = cond * both * keep(drop_seg)
        if self.high:
            coarse = image[..., ::4, ::4, ::4]
            for axis in (2, 3, 4):
                coarse = coarse.repeat_interleave(4, axis)
            cond = torch.cat([cond, coarse * both * keep(drop_coarse)], 1)
        return diffusion.loss(self.model, image, cond)

    def training_step(self, batch, _):
        loss = self.step(batch, *self.drop)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, _):
        self.log("val_loss", self.step(batch, 0, 0, 0), prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        return Prodigy(self.parameters(), lr=0.1, weight_decay=self.weight_decay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("stage", choices=("low", "high"))
    p.add_argument("train", help="folder with img.zarr and seg.zarr (x, y, z), or a zarr group with img and seg")
    p.add_argument("val")
    p.add_argument("out", help="OUT_low_res.ckpt or OUT_high_res.ckpt is written")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--size", type=int, default=256, help="edge length of the training cubes")
    p.add_argument("--batch", type=int, default=1, help="per GPU")
    p.add_argument(
        "--drop",
        type=float,
        nargs=3,
        default=(0.5, 0.5, 0),
        help="shares of crops without segmentation, coarse image, both; j0126 and LICONN models: 0 0.8 0.2",
    )
    p.add_argument("--weight_decay", type=float, default=0.01, help="H01: 0.01; j0126 and LICONN models: 0")
    p.add_argument("--val_every", type=int, default=2000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", help="checkpoint to continue from")
    args = p.parse_args()
    pl.seed_everything(42 + 1000 * int(os.environ.get("LOCAL_RANK", 0)), workers=True)
    torch.set_float32_matmul_precision("medium")
    n_gpus = torch.cuda.device_count()
    stride, folder = 4 if args.stage == "low" else 1, f"{args.out}_{args.stage}_res"
    loaders = [
        torch.utils.data.DataLoader(Crops(path, args.size, stride, n), args.batch, num_workers=args.workers)
        for path, n in ((args.train, args.steps * args.batch * n_gpus), (args.val, 100 * args.batch))
    ]
    trainer = pl.Trainer(
        devices=n_gpus,
        max_steps=args.steps,
        precision="16-mixed",
        val_check_interval=min(args.val_every, args.steps),
        logger=TensorBoardLogger(folder),
        callbacks=[ModelCheckpoint(folder, every_n_train_steps=1000, save_last=True)],
    )
    trainer.fit(Model(args.stage == "high", args.drop, args.weight_decay), *loaders, ckpt_path=args.resume)
    trainer.save_checkpoint(folder + ".ckpt", weights_only=True)
