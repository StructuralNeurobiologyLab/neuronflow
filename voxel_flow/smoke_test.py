"""CPU check on synthetic data: trains a small model, reloads it, and runs every generation task."""

import argparse
import functools
import glob
import os
import tempfile

import numpy as np
import zarr

from voxel_flow import engine, scripts, train
from voxel_flow.ops import rank_emb_to_seg

os.environ["CUDA_VISIBLE_DEVICES"] = ""

TASKS = {
    "Gen_Uncond",
    "Gen_Uncond_h01",
    "Gen_Uncond_6src",
    "Inpaint_HalfBox",
    "Inpaint_SlabZ",
    "Seg_from_Img",
    "Img_from_Seg",
    "Seg_from_Seeds",
    "Gen_Cond_All",
    "Gen_Cond_All_neck",
    "Gen_Refine2x",
}


def make_store(path, seed, side=64):
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1)
    seg = np.zeros((side,) * 3, np.uint64)
    for label in range(1, 41):
        center, radius = rng.integers(4, side - 4, 3), rng.integers(3, 8)
        seg[((grid - center) ** 2).sum(-1) <= radius**2] = label
    img = (rng.normal(128, 20, seg.shape) + 60 * (seg > 0)).clip(0, 255).astype(np.uint8)
    root = zarr.open_group(path, mode="w", zarr_format=2)
    root.create_array("img", data=img, chunks=(32, 32, 32))
    root.create_array("seg", data=seg, chunks=(32, 32, 32))


def main():
    out = tempfile.mkdtemp(prefix="voxel_flow_smoke_")
    stores = [f"{out}/{name}.zarr" for name in ("a_train", "b_train")]
    for seed, store in enumerate(stores):
        make_store(store, seed)
        name = os.path.basename(store)[:-5]
        scripts.main(
            f"pyramids --name {name} --img {store} --seg {store} --out_dir {out}/pyramids --scales 2 --patch 32".split()
        )
    data = ",".join(stores)
    scripts.main(f"stats --data_train {data} --data_val {data} --out_dir {out} --patch 32 --samples 8".split())
    engine.H3Next = functools.partial(engine.H3Next, dim=64, depth=2, heads=2, stem_ch=8, fine_ch=4)
    flags = (
        f"--data_train {data} --data_val {data} --stats_path {out}/embedding_stats_32.pt --output_dir {out} --patch_size 32 "
        "--batch_size 2 --num_workers 0 --steps 4 --steps_per_epoch 4 --no_compile --multi_scale true --max_downsample 2 "
        "--cond_mode both --generation_steps 4"
    ).split()
    train.main(flags)
    os.environ.update(VAL_SAVE_DIR=f"{out}/samples", VAL_EXTRA_TASKS="1")
    train.main(flags + ["--evaluate"])
    codes = engine.Generate3D.load_from_checkpoint(
        f"{out}/run/version_0/checkpoints/last.ckpt", map_location="cpu"
    ).target_slices["rank_emb"]
    done = set()
    for path in sorted(glob.glob(f"{out}/samples/*_rank0.npz")):
        task, gen = os.path.basename(path)[: -len("_rank0.npz")], np.load(path)["gen"]
        done.add(task)
        objects = [len(np.unique(rank_emb_to_seg(cube[codes]))) - 1 for cube in gen]
        print(f"[smoke] {task:<20} {gen.shape} -> objects per cube {objects}")
    assert done == TASKS, f"missing tasks: {TASKS - done}"
    print(f"[smoke] OK: trained 4 steps, reloaded, {len(done)} tasks sampled and decoded -> {out}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
