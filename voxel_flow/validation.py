"""Tasks and scores of the validation."""

import math
import os

import numpy as np
import torch
from skimage.metrics import variation_of_information
from skimage.segmentation import relabel_sequential

from voxel_flow import ops


def voi(gt, seg):
    gt, seg = (relabel_sequential(v.astype(np.uint64))[0] for v in (gt, seg))
    ignore = [0] if gt.any() and seg.any() else []
    return variation_of_information(gt, seg, ignore_labels=ignore)


class ValidationMixin:
    def validation_step(self, batch, batch_idx):
        rng, state = self.engine.rng, self.engine.rng and self.engine.rng.get_state()
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            loss, _ = self.compute_loss(batch)
        if rng is not None:
            rng.set_state(state)
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)
        if batch_idx == 0:
            self.first_batch = batch

    def on_validation_epoch_end(self):
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            self.run_tasks(self.first_batch)

    def withhold_scalars(self, n, dataset_ids=None, scale=1):
        n_stats, multi_scale = len(ops.STATS_KEYS), int(self.hparams.multi_scale)
        values, mask = (torch.zeros(n, self.scalar_dim, device=self.device) for _ in range(2))
        if multi_scale and scale is not None:
            values[:, n_stats], mask[:, n_stats] = math.log2(scale), 1.0
        if dataset_ids is not None:
            first = n_stats + multi_scale
            values[torch.arange(n), first + torch.as_tensor(dataset_ids)] = 1.0
            mask[:, first:] = 1.0
        return torch.cat([values, mask], dim=1)

    def run_tasks(self, batch):
        h, save, slices = self.hparams, os.environ.get("VAL_SAVE_DIR"), self.target_slices
        real, cond, scalars = self.prepare_batch(batch)
        n, size, seg = len(real), h.image_size, batch["original_seg"]
        gen = torch.Generator(device=self.device).manual_seed(h.val_seed + self.global_rank)

        def randn(rows):
            return torch.randn((rows, *real.shape[1:]), device=self.device, generator=gen)

        noise = randn(n)
        self.run_task("Gen_Uncond", noise, self.withhold_scalars(n))
        if h.num_datasets:
            self.run_task("Gen_Uncond_h01", noise, self.withhold_scalars(n, [0] * n))
        if h.num_datasets and h.multi_scale:
            ids = [(self.global_rank * n + r) % h.num_datasets for r in range(n)]
            self.run_task("Gen_Uncond_6src", noise, self.withhold_scalars(n, ids))

        def all_scalars(values):
            known = torch.ones_like(values)
            if os.environ.get("VAL_WITHHOLD_STATS"):
                known[:, : len(ops.STATS_KEYS)] = 0.0
            return torch.cat([values * known, known], dim=1)

        def given_task(tag, image, codes, others=None, **kw):
            fixed = torch.zeros_like(real) if others is None else others.expand_as(real).clone()
            fixed[:, slices["raw"]], fixed[:, slices["rank_emb"]] = image, codes
            fixed = fixed.bool()
            x = torch.where(fixed, real, randn(n))
            self.run_task(
                tag,
                x,
                self.withhold_scalars(n, scale=None),
                cond=ops.stack_cond(cond, (image, codes)),
                fixed_mask=fixed,
                **kw,
            )

        zeros, ones = (torch.full((n, 1, size, size, size), v, device=self.device) for v in (0.0, 1.0))
        half, slab = ones.clone(), ones.clone()
        half[:, :, size // 2 :] = 0.0
        thick = max(8, size // 16)
        slab[..., (size - thick) // 2 : (size - thick) // 2 + thick] = 0.0
        given_task("Inpaint_HalfBox", half, half, half, real_seg=seg)
        given_task("Inpaint_SlabZ", slab, slab, slab, real_seg=seg)
        given_task("Seg_from_Img", ones, zeros, real_seg=seg)
        if os.environ.get("VAL_EXTRA_TASKS"):
            given_task("Img_from_Seg", zeros, ones, real_img=real)
            seeds = (torch.rand(ones.shape, device=self.device, generator=gen) < 0.004).float()
            given_task("Seg_from_Seeds", ones, seeds, real_seg=seg)
            if save and self.global_rank == 0:
                np.savez_compressed(f"{save}/Real.npz", real=real.float().cpu().numpy(), seg=seg.cpu().numpy())
                np.savez_compressed(f"{save}/seeds.npz", seeds=seeds.cpu().numpy().astype(np.uint8))

        full = dict(
            scalar_cond=all_scalars(scalars), cond=ops.stack_cond(cond, (ones, ones)), real_seg=seg, real_img=real
        )
        self.run_task("Gen_Cond_All", noise, **full)
        if h.cond_mode == "both":
            self.ema_model.model.neck_route = 1.0
            self.run_task("Gen_Cond_All_neck", noise, **full)
            self.ema_model.model.neck_route = 0.0
        if h.multi_scale:
            for factor in os.environ.get("VAL_REFINE_FACTORS", "2").split(","):
                _, cond, scalars = self.prepare_batch(batch, zoom=int(factor))
                self.run_task(
                    f"Gen_Refine{factor}x",
                    noise,
                    all_scalars(scalars),
                    cond=ops.stack_cond(cond, (ones, ones)),
                    real_seg=seg,
                )

    def run_task(self, tag, noise, scalar_cond, real_seg=None, real_img=None, **kw):
        vol = self.sample(noise, scalar_cond=scalar_cond, **kw).float()
        self.log_metrics(tag, vol, real_seg, real_img)
        save = os.environ.get("VAL_SAVE_DIR")
        if save:
            os.makedirs(save, exist_ok=True)
            np.savez_compressed(f"{save}/{tag}_rank{self.global_rank}.npz", gen=vol.cpu().numpy())

    def log_metrics(self, tag, vol, real_seg=None, real_img=None):
        def gather(rows):
            return self.all_gather(torch.as_tensor(np.array(rows), dtype=torch.float32, device=self.device)).reshape(
                -1, len(rows[0])
            )

        metrics, codes = {}, vol[:, self.target_slices["rank_emb"]].cpu().numpy()
        if real_seg is not None:
            scores = [voi(gt, ops.rank_emb_to_seg(c)) for gt, c in zip(real_seg.cpu().numpy(), codes)]
            split, merge = gather(scores).mean(0).tolist()
            metrics.update(VOI_split=split, VOI_merge=merge, VOI=split + merge)
        if real_img is not None:
            images = vol[:, self.target_slices["raw"]].clamp(0, 1)
            errors = (images - real_img[:, self.target_slices["raw"]]).pow(2).flatten(1).mean(1, keepdim=True)
            metrics["PSNR"] = float(-10 * torch.log10(gather(errors.cpu().numpy()).mean()))
        if self.global_rank == 0:
            print(f"[{tag}] " + "  ".join(f"{k} {v:.5g}" for k, v in metrics.items()), flush=True)
            for k, v in metrics.items():
                self.logger.experiment.add_scalar(f"Metrics/{tag}/{k}", v, self.global_step)
