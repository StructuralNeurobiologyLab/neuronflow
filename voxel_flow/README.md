# Voxel-space flow matching (Supplementary Note 6)

Generates an image together with its segmentation. The released models are in `voxel_flow/` of the weights.

1. Check the installation (2 min on a CPU).

```bash
python -m voxel_flow.smoke_test
```

2. Download H01 and compute its 32 shape statistics.

```bash
for s in train val; do python -m downloads.fetch box h01 $s stores; done
python -m voxel_flow.scripts stats --data_train stores/h01_train --data_val stores/h01_val --out_dir data
```

3. Train on H01 with 8 GPUs: the main model, then the one with the small latent.

```bash
H01="--data_train stores/h01_train --data_val stores/h01_val --batch_size 8 --stats_path data/embedding_stats_128.pt"
python -m voxel_flow.train $H01 --run_name h01 --cond_mode concat --steps 92000
python -m voxel_flow.train $H01 --run_name h01_bottleneck --cond_mode bottleneck --steps 45000
```

`--target_components raw rank_emb affinities` also generates affinities of neighbouring voxels; the released models were trained without them.

4. Run all tasks of Fig. S6b with VOI and PSNR; the samples are written to `VAL_SAVE_DIR`.

```bash
VAL_SAVE_DIR=samples VAL_EXTRA_TASKS=1 python -m voxel_flow.train $H01 --cond_mode concat --evaluate --ckpt h01.ckpt
```

More settings: `VAL_REFINE_FACTORS=8` (refinement from 8 times coarser cubes), `VAL_LATENT_QBITS=4` (latent of 4 bits), `VAL_WITHHOLD_STATS=1` (no shape statistics).

5. Train on six data sets and up to five zoom levels. Download and convert every data set as in the first line; `STORES` lists H01, j0126, MICrONS,
Hemi-Brain, LICONN and j0251 (train or val), separated by commas.

```bash
python -m voxel_flow.scripts pyramids --name h01_train --img stores/h01_train --seg stores/h01_train --out_dir stores/pyramids
python -m voxel_flow.train --run_name six --data_train STORES --data_val STORES --stats_path STATS --multi_scale true --batch_size 8 --steps 316000 \
  --target_components raw rank_emb fg mito synapse --target_loss_weights raw=1.667 rank_emb=1.667 fg=0.556 mito=0.556 synapse=0.556 \
  --raw_intensity_norm voxel_flow/raw_intensity_norm.json --balance_cfm --cfm_cap 10
```
