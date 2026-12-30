"""Random crops of the training and validation stores."""

import json
import os

import numpy as np
import pytorch_lightning as pl
import torch
import zarr
from torch.utils.data import DataLoader, Dataset

from voxel_flow.ops import get_comprehensive_stats

ORGANELLES = {"mito": "mito", "synapse": "syn"}
# corners (x, y, z) of the labelled part of the stores that are not labelled everywhere
LABELLED = {"liconn_train": ((0, 0, 152), (4096, 4096, 1248)), "liconn_val": ((0, 0, 152), (4096, 3688, 1248))}


def open_array(path, key):
    if os.path.isdir(os.path.join(path, f"{key}.zarr")):
        return zarr.open(os.path.join(path, f"{key}.zarr"), mode="r")
    root = zarr.open(path, mode="r")
    return root[key] if hasattr(root, "array_keys") else root


def store_name(path):
    return os.path.basename(path.rstrip("/")).removesuffix(".zarr")


def random_crop(path, shape, patch, rng, scale=1):
    lo, hi = LABELLED.get(store_name(path), ((0, 0, 0), [n * scale for n in shape]))
    lo, hi = [-(-a // scale) for a in lo], [min(n, b // scale) - patch for n, b in zip(shape, hi)]
    return tuple(slice(o, o + patch) for o in [int(rng.integers(a, b + 1)) for a, b in zip(lo, hi)])


def read(array, box):
    x = np.asarray(array[box])
    return x[..., 0] if x.ndim == 4 else x


def intensity_window(spec_path, store):
    if not spec_path:
        return None
    windows = json.load(open(spec_path))
    dataset = store_name(store).removesuffix("_train").removesuffix("_val")
    if dataset not in windows:
        return None
    (lo, hi), (ref_lo, ref_hi) = windows[dataset], windows["__ref__"]
    return (ref_hi - ref_lo) / (hi - lo), lo, ref_lo


def apply_window(raw, window):
    if window is None:
        return raw
    gain, lo, ref_lo = window
    out = np.clip((raw - lo) * gain + ref_lo, 1.0 / 255.0, 1.0).astype(raw.dtype)
    out[raw == 0] = 0.0
    return out


class GlobalRng:
    def choice(self, a):
        return np.random.choice(a)

    def integers(self, lo, hi):
        return np.random.randint(lo, hi)

    def random(self):
        return np.random.rand()


class Store:
    def __init__(self, path, patch, max_downsample, window_spec):
        self.path, self.patch, self.window = path, patch, intensity_window(window_spec, path)
        self.levels = {1: (open_array(path, "img"), open_array(path, "seg"))}
        self.organelles = {}
        for name, key in ORGANELLES.items():
            try:
                array = open_array(path, key)
            except (KeyError, FileNotFoundError):
                continue
            if array.shape != self.levels[1][1].shape:
                raise ValueError(
                    f"{path}: {key} has the shape {array.shape}, the labels have {self.levels[1][1].shape}"
                )
            self.organelles[name] = array
        scale = 2
        while scale <= max_downsample:
            level = os.path.join(os.path.dirname(path.rstrip("/")), "pyramids", f"{store_name(path)}_ds{scale}.zarr")
            if os.path.isdir(level):
                self.levels[scale] = (open_array(level, "img"), open_array(level, "seg"))
            else:
                print(f"[data] {path}: no pyramid level {scale} ({level})")
            scale *= 2

    def draw(self, rng):
        scale = int(rng.choice(sorted(self.levels)))
        img, seg = self.levels[scale]
        phase = (int(rng.integers(0, seg.shape[0])),) if seg.ndim == 4 else ()
        crop = random_crop(self.path, seg.shape[-3:], self.patch, rng, scale)
        flips = tuple(ax for ax in range(3) if rng.random() < 0.5)

        def flipped(array, box):
            return np.ascontiguousarray(np.flip(read(array, box), flips))

        raw, seg = flipped(img, phase + crop), flipped(seg, phase + crop).astype(np.int64)
        raw = apply_window(raw.astype(np.float32) / 255.0, self.window)
        sample = {
            "raw": torch.from_numpy(raw)[None],
            "original_seg": torch.from_numpy(seg),
            "target_ds": torch.tensor(scale),
        }
        for name in ORGANELLES:
            labelled = scale == 1 and name in self.organelles
            mask = flipped(self.organelles[name], crop) > 0 if labelled else np.zeros(seg.shape)
            sample[name] = torch.from_numpy(mask.astype(np.float32))[None]
            sample[f"has_{name}"] = torch.tensor(float(labelled))
        sample["stats"] = torch.from_numpy(get_comprehensive_stats(seg))
        return sample


class CropDataset(Dataset):
    def __init__(self, paths, length, patch, max_downsample, window_spec, validation):
        self.paths, self.length, self.validation = paths, length, validation
        self.args = (patch, max_downsample, window_spec)
        self.stores = None

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.stores is None:
            self.stores = [Store(p, *self.args) for p in self.paths]
        k = 0
        if len(self.stores) > 1:
            rng = np.random.default_rng([20260911, idx]) if self.validation else GlobalRng()
            k = int(rng.integers(0, len(self.stores)))
        sample = self.stores[k].draw(np.random.default_rng([20260907, idx]) if self.validation else GlobalRng())
        return {**sample, "dataset_id": torch.tensor(k)}


class CropDataModule(pl.LightningDataModule):
    def __init__(self, args):
        super().__init__()
        self.args = args

    def _loader(self, paths, n_batches, validation):
        a = self.args
        dataset = CropDataset(
            paths.split(","),
            n_batches * a.batch_size,
            a.patch_size,
            a.max_downsample if a.multi_scale and not validation else 1,
            a.raw_intensity_norm,
            validation,
        )
        step, rank = 0 if validation else self.trainer.global_step, self.trainer.global_rank

        def seed_worker(worker):
            state = np.random.SeedSequence([a.seed, int(validation), rank, worker, step]).generate_state(2)
            np.random.seed(state[0])
            torch.manual_seed(int(state[1]))

        return DataLoader(
            dataset,
            a.batch_size,
            shuffle=not validation,
            num_workers=a.num_workers,
            drop_last=True,
            pin_memory=True,
            persistent_workers=a.num_workers > 0,
            worker_init_fn=seed_worker,
            multiprocessing_context="fork" if a.num_workers > 0 else None,
        )

    def train_dataloader(self):
        return self._loader(self.args.data_train, self.args.steps_per_epoch, False)

    def val_dataloader(self):
        return self._loader(self.args.data_val, max(self.trainer.world_size, min(100, self.args.steps_per_epoch)), True)
