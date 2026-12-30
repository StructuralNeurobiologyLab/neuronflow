"""CREMI fine-tuning and evaluation of the BANIS scaling models. VOI as in cremi_python."""

import argparse
import itertools
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SPLITS = {"train": (0, 800), "val": (800, 1025), "test": (1025, 1250)}
THRESHOLDS = [round(float(1 / (1 + np.exp(-0.2 * k))), 4) for k in range(-1, 16)]
MIN_SIZES = [0, 50, 300, 1000]


def prepare(a):
    import h5py
    import zarr

    for i, sample in enumerate("ABC"):
        with h5py.File(f"{a.hdf}/sample_{sample}.hdf") as f:
            raw, ids = f["volumes/raw"][:], f["volumes/labels/neuron_ids"][:]
        for split, (x0, x1) in SPLITS.items():
            seg = np.unique(ids[:, :, x0:x1], return_inverse=True)[1].reshape(*ids.shape[:2], x1 - x0) + 1
            g = zarr.open_group(f"{a.data}/cremi/{split}/seed{i}/data.zarr", mode="w")
            for name, x in (("img", raw[:, :, x0:x1, None]), ("seg", seg.astype(np.uint32))):
                g.create_array(name, shape=x.shape, dtype=x.dtype, chunks=(64, 512, 512, 1)[: x.ndim])[:] = x


def finetune(a):
    import pytorch_lightning as pl
    import torch
    from BANIS import BANIS
    from data import get_syn_train_data

    class Finetune(BANIS):
        register_activation_hooks = log_weight_stats = on_validation_epoch_end = on_train_end = lambda self: None

    pl.seed_everything(a.seed, workers=True)
    torch.set_float32_matmul_precision("medium")
    model = Finetune.load_from_checkpoint(a.ckpt, map_location="cpu")
    model.hparams.update(learning_rate=2e-4, weight_decay=1e-2, scheduler=True, n_steps=a.n_steps)
    train = get_syn_train_data(
        argparse.Namespace(
            base_data_path=a.data,
            data_setting="cremi",
            small_size=64,
            long_range=int(model.hparams.long_range),
            augment=True,
            drop_slice_prob=0.05,
            shift_slice_prob=0.05,
            intensity_aug=True,
            noise_scale=0.5,
            affine=0.5,
            affine_scale=0.2,
            affine_shear=0.5,
            shift_magnitude=10,
            mul_int=0.1,
            add_int=0.1,
        )
    )
    trainer = pl.Trainer(
        default_root_dir=a.run,
        max_steps=a.n_steps,
        accelerator="gpu",
        devices=1,
        precision="16-mixed",
        limit_val_batches=0,
        num_sanity_val_steps=0,
        gradient_clip_val=1.0,
        enable_progress_bar=False,
        callbacks=[
            pl.callbacks.ModelCheckpoint(dirpath=f"{a.run}/checkpoints", every_n_train_steps=2000, save_last=True)
        ],
    )
    trainer.fit(
        model,
        torch.utils.data.DataLoader(
            train, batch_size=8, num_workers=16, shuffle=True, drop_last=True, persistent_workers=True, pin_memory=True
        ),
    )


def predict(a):
    import torch
    import zarr
    from BANIS import BANIS
    from inference import patched_inference

    torch.serialization.add_safe_globals([defaultdict, float])  # stored by BANIS in new checkpoints
    model = BANIS.load_from_checkpoint(a.ckpt, map_location="cpu").cuda().eval()
    os.makedirs(a.pred, exist_ok=True)
    for split, i in itertools.product(("val", "test"), range(3)):
        img = zarr.open(f"{a.data}/cremi/{split}/seed{i}/data.zarr", mode="r")["img"]
        with torch.no_grad(), torch.autocast("cuda"):
            aff = patched_inference(img, model, small_size=64, prediction_channels=3, divide=255)
        np.save(f"{a.pred}/{split}{i}.npy", aff.astype(np.float16))


def border(section, distance=25 / 4):
    from scipy.ndimage import distance_transform_edt

    p = np.pad(section, 1, mode="edge")
    inside = (section == p[:-2, 1:-1]) & (section == p[2:, 1:-1]) & (section == p[1:-1, :-2]) & (section == p[1:-1, 2:])
    return distance_transform_edt(inside) <= distance


def score(job):
    data, pred, split, i, threshold = job
    import zarr
    from inference import compute_connected_component_segmentation
    from skimage.metrics import variation_of_information
    from skimage.segmentation import watershed

    gt = zarr.open(f"{data}/cremi/{split}/seed{i}/data.zarr", mode="r")["seg"][:]
    aff = np.load(f"{pred}/{split}{i}.npy").astype(np.float32)
    keep = ~np.stack([border(s) for s in gt])
    boundary, edges = np.zeros(gt.shape, np.float32), np.zeros(gt.shape, np.float32)
    for axis, x in enumerate(aff):
        x, b, e = (np.moveaxis(v, axis, 0) for v in (x, boundary, edges))
        b += x
        e += 1
        b[1:] += x[:-1]
        e[1:] += 1
    boundary = 1 - boundary / edges
    seg = compute_connected_component_segmentation(aff > threshold)
    out = {"none": variation_of_information(gt[keep], seg[keep])}
    size = np.bincount(seg.ravel())
    for m in MIN_SIZES:
        markers = np.where(size[seg] < m, 0, seg)
        filled = watershed(boundary, markers=markers) if markers.any() else np.ones_like(seg)
        out[str(m)] = variation_of_information(gt[keep], filled[keep])
    return split, i, threshold, out


def evaluate(a):
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(score, [(a.data, a.pred, "val", i, t) for t in THRESHOLDS for i in range(3)]))
        result = {}
        for name, sizes in (("components", ["none"]), ("filled", [str(m) for m in MIN_SIZES])):
            mean = {(t, m): np.mean([sum(r[3][m]) for r in rows if r[2] == t]) for t in THRESHOLDS for m in sizes}
            t, m = min(mean, key=mean.get)
            test = [r[3][m] for r in pool.map(score, [(a.data, a.pred, "test", i, t) for i in range(3)])]
            result[name] = {
                "threshold": t,
                "min_size": m,
                "val_voi": float(mean[t, m]),
                "test_voi": float(np.sum(test) / 3),
                "test_split_merge": np.array(test).tolist(),
            }
            print(name, result[name])
    json.dump(result, open(a.result, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(required=True)
    for f, names in (
        (prepare, ["hdf", "data"]),
        (finetune, ["data", "ckpt", "run"]),
        (predict, ["data", "ckpt", "pred"]),
        (evaluate, ["data", "pred", "result"]),
    ):
        p = sub.add_parser(f.__name__)
        for n in names:
            p.add_argument(n)
        p.set_defaults(f=f)
        if f is finetune:
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--n_steps", type=int, default=10000)
        if f is evaluate:
            p.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    a.f(a)
