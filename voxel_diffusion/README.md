# Voxel-space diffusion: images for a given segmentation

Two models in a row: every 4th voxel first, then all voxels. Models in `voxel_diffusion/` of the weights: j0126 (used for NISB), h01, liconn; in `fib25/`: FIB-25.

```bash
# images for a NISB cube, or for any folder with data.zarr/seg (x, y, z) and optionally skeleton.pkl; 6.5 h per gigavoxel on an A40
python -m voxel_diffusion.generate NISB/base/train/seed0 OUT/train/seed0 --models voxel_diffusion/j0126        # --size 256 256 256: a corner

# your own data: TRAIN and VAL hold img.zarr (uint8) and seg.zarr (x, y, z). Example: H01, Fig. S2
python -m downloads.fetch box h01 train stores && python -m downloads.fetch box h01 val stores
python -m voxel_diffusion.train low stores/h01_train stores/h01_val models/my        # on all GPUs of the node; then the same with `high`
for c in train/seed0 train/seed1 train/seed2 train/seed3 train/seed4 val/seed100 test/seed101; do      # NISB segmentations at 33 nm
    python -m voxel_diffusion.generate NISB/base/$c GENERATED/h01/$c --models $PWD/models/my --z_scale 0.60606
done
CMD="python BANIS.py --seed 0 --base_data_path $PWD/GENERATED --save_path $PWD/RUNS"
(cd $BANIS && $CMD --data_setting h01 --n_steps 100000)      # BANIS on them; ends with the test NERL
```

NISB: `--guidance 2` for pos_guidance, `--guidance -0.5` for neg_guidance, 0 for all others; `--models voxel_diffusion/liconn --unsorted` for liconn. The
published high-resolution images are not reproduced voxel by voxel, because the seed is set again before the high-resolution stage. The images of Supplementary
Note 4 were made in the unsorted order too, by H01 models trained for 20,000 steps on 8 GPUs (`--steps 20000 --drop 0.2 0.8 0 --weight_decay 0`), which are not
among the released weights: the commands above give other images.
