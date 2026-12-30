"""Lightning module: inputs, conditioning, losses, averaged weights."""

import copy

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from prodigyopt import Prodigy

from voxel_flow import ops
from voxel_flow.flow import FlowMatching
from voxel_flow.model import H3Next
from voxel_flow.validation import ValidationMixin

EMA_DECAY = 0.999
SCALE_KEEP_P = 0.9
SELF_COND_P = 0.1
NECK_SEES_BOTH_P = 0.5


def subsample(x, step, offset):
    for axis, o in zip((-3, -2, -1), offset):
        i = torch.arange(x.shape[axis], device=x.device)
        x = x.index_select(axis, o + (i - o).clamp(min=0) // step * step)
    return x


class Generate3D(ValidationMixin, pl.LightningModule):
    def __init__(
        self,
        image_size=128,
        timesteps=100,
        target_components=("raw", "rank_emb"),
        cond_mode="both",
        cond_bottleneck_dim=8,
        cfm_weight=0.2,
        cfm_cap=100.0,
        balance_cfm=False,
        target_loss_weights=None,
        multi_scale=False,
        max_downsample=16,
        num_datasets=0,
        stats_path="",
        val_seed=42,
        seed=42,
        **ignored,
    ):
        super().__init__()
        self.save_hyperparameters()
        h = self.hparams
        self.target_slices, channels = {}, 0
        for name, width in ops.WIDTHS.items():
            if name in target_components:
                self.target_slices[name] = slice(channels, channels + width)
                channels += width
        stats = torch.load(stats_path, map_location="cpu")["train_embs"]
        self.register_buffer("train_mean", torch.median(stats, dim=0).values)
        self.register_buffer("train_std", torch.std(stats, dim=0))
        self.scalar_dim = len(ops.STATS_KEYS) + bool(multi_scale) + num_datasets
        model = H3Next(
            channels,
            sum(ops.WIDTHS[c] + 1 for c in ops.COND_COMPONENTS),
            self.scalar_dim,
            cond_mode,
            cond_bottleneck_dim,
        )
        self.engine = FlowMatching(
            model,
            image_size,
            timesteps,
            self.target_slices,
            **{k: h[k] for k in ("cfm_weight", "cfm_cap", "balance_cfm", "target_loss_weights")},
        )
        self.ema_model = copy.deepcopy(self.engine).requires_grad_(False)
        self.barcode_rng = None

    def on_load_checkpoint(self, checkpoint):
        checkpoint["state_dict"] = {k.replace("._orig_mod.", "."): v for k, v in checkpoint["state_dict"].items()}

    def on_train_start(self):
        seed = self.hparams.seed + 1_000_003 * self.global_step
        np.random.seed((seed + 10_007 * self.global_rank) % 2**31)
        torch.manual_seed((seed + 10_007 * self.global_rank) % 2**31)
        self.barcode_rng = torch.Generator(device=self.device).manual_seed(seed + 7_500_013 * (self.global_rank + 1))
        self.engine.rng = torch.Generator(device=self.device).manual_seed(seed + 1_000_003 * (self.global_rank + 1))

    def configure_optimizers(self):
        return Prodigy(self.parameters(), lr=0.1, weight_decay=0.01)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        with torch.no_grad():
            for ema, p in zip(self.ema_model.parameters(), self.engine.parameters()):
                ema.mul_(EMA_DECAY).add_(p, alpha=1 - EMA_DECAY)

    def prepare_batch(self, batch, zoom=None):
        seg = batch["original_seg"]
        rank_emb = ops.compute_rank_embedding(seg, self.barcode_rng if self.training else None)
        parts = {**batch, "rank_emb": rank_emb, "fg": (seg > 0).float().unsqueeze(1)}
        if "affinities" in self.target_slices:
            parts["affinities"] = ops.compute_affinities(seg)
        target = torch.cat([parts[name] for name in self.target_slices], dim=1)
        cond = [parts[name] for name in ops.COND_COMPONENTS]
        if self.hparams.multi_scale:
            copies = [self._zoom_step(int(scale), zoom) for scale in batch["target_ds"]]
            cond = [torch.cat([subsample(c[i : i + 1], *copy) for i, copy in enumerate(copies)]) for c in cond]
        scalars = [(batch["stats"] - self.train_mean) / torch.where(self.train_std == 0, 1.0, self.train_std)]
        if self.hparams.multi_scale:
            scalars.append(torch.log2(batch["target_ds"].float()).view(-1, 1))
        if self.hparams.num_datasets:
            scalars.append(F.one_hot(batch["dataset_id"], self.hparams.num_datasets).float())
        return target, cond, torch.cat(scalars, dim=1)

    def _zoom_step(self, scale, zoom):
        step, offset = zoom or 1, (0, 0, 0)
        if self.training:
            coarser = [2**i for i in range(5) if scale < 2**i <= self.hparams.max_downsample]
            if coarser and torch.rand(1).item() >= SELF_COND_P:
                step = coarser[ops.randint(0, len(coarser))] // scale
                offset = [ops.randint(0, step) for _ in range(3)]
        return step, offset

    def mask_scalars(self, scalars):
        n, n_stats, multi_scale = len(scalars), len(ops.STATS_KEYS), int(self.hparams.multi_scale)

        def rand(width=1):
            return torch.rand(n, width, device=self.device)

        rate = rand()
        widths = [k for k in (multi_scale, self.hparams.num_datasets) if k]
        mask = torch.cat([rand(n_stats) < rate] + [(rand() < rate).expand(n, k) for k in widths], 1).float()
        if multi_scale:
            mask[:, n_stats : n_stats + 1] = (rand() < SCALE_KEEP_P).float()
        return torch.cat([scalars * mask, mask], dim=1)

    def compute_loss(self, batch):
        target, cond, scalars = self.prepare_batch(batch)
        n = len(target)
        masks = ops.sample_conditioning(batch["original_seg"])
        scalar_cond = self.mask_scalars(scalars)
        valid = None
        if any(name in self.target_slices and not batch[f"has_{name}"].all() for name in ("mito", "synapse")):
            valid = torch.ones(n, target.shape[1], 1, 1, 1, device=self.device)
            for name in {"mito", "synapse"} & set(self.target_slices):
                valid[:, self.target_slices[name]] = batch[f"has_{name}"].view(n, 1, 1, 1, 1)
        neck_cond = None
        if self.hparams.cond_mode == "both":
            both = torch.rand(n, device=self.device) < NECK_SEES_BOTH_P
            which = torch.randint(len(cond), (n,), device=self.device)
            seen = [torch.ones_like(masks[0]) * (both | (which == i)).view(n, 1, 1, 1, 1) for i in range(len(cond))]
            neck_cond = ops.stack_cond(cond, seen)
        return self.engine(
            target, ops.stack_cond(cond, masks), scalar_cond, scalars[:, : len(ops.STATS_KEYS)], valid, neck_cond
        )

    def training_step(self, batch, batch_idx):
        loss, parts = self.compute_loss(batch)
        self.log_dict({"train_loss": loss, **parts}, prog_bar=True, sync_dist=True)
        return loss

    def sample(self, noise, **kw):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            return self.ema_model.sample(noise, **kw)
