"""Trains the voxel-space flow-matching model, or evaluates a checkpoint."""

import argparse
import os

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from voxel_flow.data import CropDataModule
from voxel_flow.engine import Generate3D
from voxel_flow.model import COND_MODES
from voxel_flow.ops import WIDTHS


class SkipNonFiniteGrads(Callback):
    in_a_row = 0

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        grads = [p.grad for p in pl_module.parameters() if p.grad is not None]
        finite = torch.stack([torch.isfinite(g).all() for g in grads]).all().float()
        self.in_a_row = self.in_a_row + 1 if pl_module.all_gather(finite).min() == 0 else 0
        if self.in_a_row:
            print(f"[train] step {trainer.global_step}: gradient not finite, step skipped", flush=True)
            for g in grads:
                g.zero_()
            trainer.should_stop = self.in_a_row >= 3


def boolean(text):
    return {"true": True, "false": False}[text.lower()]


def weight(text):
    name, value = text.split("=")
    return name, float(value)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter, allow_abbrev=False
    )
    p.add_argument("--data_train", required=True, help="training store, or a comma-separated list (H01 first)")
    p.add_argument("--data_val", required=True, help="validation stores in the same order")
    p.add_argument(
        "--raw_intensity_norm", default="", help="JSON of contrast windows per dataset, mapped onto the window of H01"
    )
    p.add_argument("--output_dir", default="experiments")
    p.add_argument("--run_name", default="run", help="a run resumes from OUTPUT_DIR/RUN_NAME if it holds a checkpoint")
    p.add_argument("--ckpt", help="checkpoint to evaluate or to start from; the released ones give only the weights")
    p.add_argument("--evaluate", action="store_true", help="run the validation only")
    p.add_argument("--no_compile", action="store_true", help="without torch.compile")
    p.add_argument(
        "--target_components", nargs="+", default=["raw", "rank_emb"], choices=list(WIDTHS), help="generated channels"
    )
    p.add_argument(
        "--cond_mode", default="both", choices=COND_MODES, help="route of the conditioning, see model.H3Next"
    )
    p.add_argument(
        "--multi_scale", type=boolean, default=False, help="train on pyramid levels, conditioned on a coarser copy"
    )
    p.add_argument("--max_downsample", type=int, default=16, help="coarsest pyramid level")
    p.add_argument(
        "--target_loss_weights", nargs="+", type=weight, default=[], metavar="NAME=W", help="weight per component"
    )
    p.add_argument("--cfm_cap", type=float, default=100.0, help="cap of the contrastive term per voxel")
    p.add_argument("--balance_cfm", action="store_true", help="divide the contrastive term by the number of components")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch_size", type=int, default=4, help="per GPU")
    p.add_argument("--patch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4, help="data loader processes per GPU")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps_per_epoch", type=int, default=1000)
    p.add_argument("--generation_steps", type=int, default=100)
    p.add_argument("--val_seed", type=int, default=42, help="seed of the noise of all samples")
    p.add_argument("--stats_path", required=True, help="descriptors of the training data (scripts.py stats)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("medium")
    pl.seed_everything(args.seed, workers=True)
    n_stores = len(args.data_train.split(","))
    model = Generate3D(
        image_size=args.patch_size,
        timesteps=args.generation_steps,
        num_datasets=n_stores if n_stores > 1 else 0,
        **{**vars(args), "target_loss_weights": dict(args.target_loss_weights)},
    )
    if not args.no_compile:
        for engine in (model.engine, model.ema_model):
            engine.model.compile(dynamic=False)
    logger = TensorBoardLogger(args.output_dir, name=args.run_name, version=0, default_hp_metric=False)
    last = os.path.join(logger.log_dir, "checkpoints", "last.ckpt")
    ckpt = last if os.path.exists(last) and not (args.evaluate and args.ckpt) else args.ckpt
    if ckpt and not args.evaluate:
        weights = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
        if "optimizer_states" not in weights:
            model.on_load_checkpoint(weights)
            model.load_state_dict(weights["state_dict"])
            ckpt = None
    nodes, gpus = int(os.environ.get("SLURM_JOB_NUM_NODES", 1)), torch.cuda.device_count()
    trainer = pl.Trainer(
        accelerator="gpu" if gpus else "cpu",
        devices=gpus or 1,
        num_nodes=nodes,
        strategy="ddp" if gpus * nodes > 1 else "auto",
        precision="bf16-mixed",
        max_steps=args.steps,
        gradient_clip_val=0.1,
        check_val_every_n_epoch=25,
        num_sanity_val_steps=0,
        logger=logger,
        callbacks=[
            SkipNonFiniteGrads(),
            ModelCheckpoint(filename="{step}", every_n_train_steps=5000, save_top_k=-1, save_last=True),
        ],
    )
    run = trainer.validate if args.evaluate else trainer.fit
    run(model, datamodule=CropDataModule(args), ckpt_path=ckpt)


if __name__ == "__main__":
    main()
