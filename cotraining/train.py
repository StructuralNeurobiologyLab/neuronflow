"""BANIS on the j0126 ground-truth cubes with a share of synthetic images. Accepts all options of BANIS.py."""

import argparse
import json
import os
import sys

import numpy as np
import pytorch_lightning as pl
import torch
import zarr
from lightning_fabric.utilities.data import pl_worker_init_function
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.plugins.environments import LightningEnvironment
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "banis"))
import BANIS  # noqa: E402
import data  # noqa: E402


def real_subset(path, share, seed):
    names = sorted(n for n in os.listdir(path) if n.endswith(".zarr"))
    if share >= 1:
        return names
    voxels = np.array([np.prod(zarr.open(f"{path}/{n}", mode="r")["/volumes/labels/neuron_ids"].shape) for n in names])
    order = np.random.RandomState(10_000 + seed).permutation(len(names))
    n = int(np.argmin(np.abs(np.cumsum(voxels[order]) / voxels.sum() - share))) + 1
    return sorted(names[i] for i in order[:n])


def real_data(path, names):
    def load(_, augment_args=None, **options):
        cubes = [zarr.open(f"{path}/{n}", mode="r") for n in names]
        return ConcatDataset(
            [
                data.AffinityDataset(
                    seg=c["/volumes/labels/neuron_ids"][:].astype(np.int64),
                    augment_args=augment_args,
                    img=(c["/volumes/raw"][:][..., None] / 255).astype(np.float16),
                    long_range=augment_args.long_range,
                    **options,
                )
                for c in cubes
            ]
        )

    return load


def synthetic_data(args):
    names = sorted(s for s in os.listdir(args.syn_path) if "seed" in s)
    stores = [zarr.open(f"{args.syn_path}/{s}/data.zarr", mode="r") for s in names]
    return ConcatDataset(
        [
            data.AffinityDataset(
                seg=s["seg"],
                img=s["img"],
                long_range=args.long_range,
                augment=args.augment,
                augment_args=args,
                divide=255.0,
                small_size=args.small_size,
            )
            for s in stores
        ]
    )


class MixedDataset(torch.utils.data.Dataset):
    def __init__(self, datasets, weights):
        self.datasets, self.weights = datasets, weights

    def __getitem__(self, index):
        d = np.random.choice(len(self.datasets), p=self.weights)
        return self.datasets[d][index if d == len(self.datasets) - 1 else np.random.randint(len(self.datasets[d]))]

    def __len__(self):
        return len(self.datasets[-1])


def affinity_datasets(d):
    if isinstance(d, data.AffinityDataset):
        return [d]
    return [x for sub in getattr(d, "datasets", []) for x in affinity_datasets(sub)]


def seed_worker(worker_id):
    pl_worker_init_function(worker_id, rank=0)
    seed = torch.initial_seed() % 2**32
    for k, d in enumerate(affinity_datasets(torch.utils.data.get_worker_info().dataset)):
        if hasattr(d, "affine_aug"):
            d.affine_aug.set_random_state(seed=(seed + 1_000_003 * (k + 1)) % 2**32)


def main():
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--syn_path", help="generated images: folder with seed*/data.zarr; not needed with --synthetic 0")
    p.add_argument("--real_frac", type=float, default=1.0, help="share of the ground-truth voxels")
    if {"-h", "--help"} & set(sys.argv):
        p.print_help()
        BANIS.parse_args()
    ours, sys.argv[1:] = p.parse_known_args()
    args = argparse.Namespace(**vars(BANIS.parse_args()), **vars(ours))
    run_dir = os.path.abspath(args.run_dir)
    os.makedirs(run_dir, exist_ok=True)
    cubes = real_subset(args.real_data_path, args.real_frac, args.seed)
    json.dump({**vars(args), "real_cubes": cubes}, open(f"{run_dir}/run_config.json", "w"), indent=1)

    data.get_seg_dataset = real_data(args.real_data_path, cubes)
    data.get_syn_train_data = synthetic_data
    data.WeightedConcatDataset = MixedDataset
    data.set_determinism = lambda **kw: None  # would give all loader processes the same augmentations
    # no whole-cube validation, diagnostics or gradient clipping
    for hook in (
        "on_validation_epoch_end",
        "on_train_end",
        "setup",
        "log_input",
        "log_weight_stats",
        "configure_gradient_clipping",
    ):
        setattr(BANIS.BANIS, hook, lambda self, *a, **kw: None)

    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("medium")
    train_data, val_data, args.num_input_channels = data.load_data(args)
    args.save_dir = run_dir
    model = BANIS.BANIS(**vars(args))
    model.plotted = True  # otherwise set by the replaced hook `setup`
    last = f"{run_dir}/checkpoints/last.ckpt"
    resume = last if os.path.exists(last) else None
    if resume:
        step = torch.load(last, map_location="cpu", weights_only=False)["global_step"]
        pl.seed_everything(args.seed + 7919 * step, workers=True)
    trainer = pl.Trainer(
        plugins=[LightningEnvironment()],
        accelerator="gpu",
        devices=1,
        precision="16-mixed",
        max_steps=args.n_steps,
        benchmark=True,
        log_every_n_steps=args.log_every_n_steps,
        limit_val_batches=100,
        val_check_interval=args.val_check_interval,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        callbacks=[
            ModelCheckpoint(dirpath=f"{run_dir}/checkpoints", save_top_k=0, save_last=True, every_n_train_steps=500),
            LearningRateMonitor(logging_interval="step"),
        ],
        logger=TensorBoardLogger(os.path.dirname(run_dir), name=os.path.basename(run_dir), version="default"),
    )
    loader = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        worker_init_fn=seed_worker,
        multiprocessing_context="fork",  # keeps the replaced functions
    )
    trainer.fit(
        model,
        DataLoader(train_data, shuffle=True, drop_last=True, **loader),
        DataLoader(val_data, **loader),
        ckpt_path=resume,
        weights_only=False,
    )


if __name__ == "__main__":
    main()
