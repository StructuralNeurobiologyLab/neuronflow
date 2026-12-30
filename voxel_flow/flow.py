"""Rectified flow with the contrastive term, and sampling with given voxels."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

FEATURE_WEIGHT = 0.001


def integrate(velocity, x, times, given=None, fixed=None, background=None, passes=lambda t, t_next: 1):
    for t, t_next in tqdm(list(zip(times[:-1], times[1:])), desc="sampling", leave=False):
        for repeat in range(passes(t, t_next)):
            if repeat:
                c = t / t_next
                variance = ((1 - t) ** 2 - (c * (1 - t_next)) ** 2).clamp(min=0)
                x = torch.where(fixed, t * given + (1 - t) * background, c * x + variance.sqrt() * torch.randn_like(x))
            x = x + velocity(x, t) * (t_next - t)
            if fixed is not None:
                x = torch.where(fixed, t_next * given + (1 - t_next) * background, x)
    return x if fixed is None else torch.where(fixed, given, x)


class FlowMatching(nn.Module):
    def __init__(
        self,
        model,
        image_size,
        timesteps,
        target_slices,
        cfm_weight=0.2,
        cfm_cap=100.0,
        balance_cfm=False,
        target_loss_weights=None,
    ):
        super().__init__()
        self.model, self.image_size, self.timesteps = model, image_size, timesteps
        self.target_slices, self.target_loss_weights = target_slices, target_loss_weights or {}
        self.cfm_weight, self.cfm_cap, self.balance_cfm = cfm_weight, cfm_cap, balance_cfm
        self.rng = None

    def component_loss(self, pred, target, name, valid, cap=None):
        sl = self.target_slices[name]
        se = (pred[:, sl] - target[:, sl]) ** 2
        se = se.clamp(max=cap) if cap else se
        if valid is None:
            return se.mean()
        m = valid[:, sl].to(se.dtype)
        return (se * m).sum() / m.expand_as(se).sum().clamp(min=1.0)

    def forward(self, x, cond, scalar_cond, stats_target, valid=None, neck_cond=None):
        n, device = len(x), x.device
        t = torch.sigmoid(torch.randn((n,), device=device, generator=self.rng) * 1.6 - 1.0)
        noise = torch.randn(x.shape, dtype=x.dtype, device=device, generator=self.rng)
        tv = t.view(-1, 1, 1, 1, 1)
        flow = x - noise
        pred, stats = self.model(tv * x + (1 - tv) * noise, t, cond=cond, scalar_cond=scalar_cond, neck_cond=neck_cond)
        parts = {f"loss_{k}": self.component_loss(pred, flow, k, valid) for k in self.target_slices}
        weights = {k: self.target_loss_weights.get(k, 1.0) for k in self.target_slices}
        loss = parts["loss_flow"] = sum(parts[f"loss_{k}"] * w for k, w in weights.items()) / len(weights)
        if self.cfm_weight > 0 and n > 1:
            repel = self.component_loss(pred, torch.roll(flow, 1, 0), "rank_emb", valid, self.cfm_cap)
            parts["loss_cfm"] = -repel * weights["rank_emb"] / (len(weights) if self.balance_cfm else 1)
            loss = loss + self.cfm_weight * parts["loss_cfm"]
        parts["loss_feat"] = F.mse_loss(stats, stats_target)
        return loss + FEATURE_WEIGHT * parts["loss_feat"], parts

    @torch.no_grad()
    def sample(self, noise, cond=None, scalar_cond=None, fixed_mask=None, chunk=8):
        out = []
        for i in range(0, len(noise), chunk):
            part = [None if v is None else v[i : i + chunk] for v in (noise, cond, scalar_cond, fixed_mask)]
            out.append(self._sample(*part))
        return torch.cat(out)

    def _sample(self, x, cond, scalar_cond, fixed):
        def velocity(x, t):
            return self.model(x, t.repeat(len(x)), cond=cond, scalar_cond=scalar_cond)[0]

        times = torch.linspace(0.0, 1.0, self.timesteps + 1, device=x.device)
        if fixed is None:
            return integrate(velocity, x, times)
        background = torch.randn_like(x)
        return integrate(
            velocity,
            torch.where(fixed, background, x),
            times,
            x,
            fixed,
            background,
            passes=lambda t, t_next: 2 if 0 < t and t_next < 1 else 1,
        )
