# Commands for the figures and tables

Run them in this folder. Checkpoint paths are relative to `NF_ROOT`. Times: one A40 GPU. +-: 95 % CI.
The release was tested with `environment.yaml`. The results of the paper were made with older versions: NeuronFlow with Python 3.12 and PyTorch 2.11,
`voxel_flow` with Python 3.13 and PyTorch 2.9.1 (both CUDA 12.8).

```bash
NG=https://s3.nexus.mpcdf.mpg.de/nisb-ng/ng
# branch paper-faithful (45c981f). cotraining/ needs branch j0126-cotraining-slim (61ebaca): only that one has the code for the j0126 volume, but it
# lacks the prediction in patches that the commands here use
BANIS=/path/to/banis       # git clone -b paper-faithful https://github.com/StructuralNeurobiologyLab/banis; also needs:
pip install --no-build-isolation git+https://github.com/funkelab/funlib.evaluate.git@d2852b355910ee8081d0f6edc787c80cb94db909
# the exact packages of environment.yaml, in case it cannot be solved any more
conda create -n neuronflow --file locks/conda-linux-64.txt && conda activate neuronflow
pip install --no-deps -r locks/pip.txt && pip install --no-deps --no-build-isolation -r locks/pip_git.txt
# all checkpoints
hf download rieger-fr/neuronflow --local-dir WEIGHTS && export NF_ROOT=$PWD/WEIGHTS
```

## Data

```bash
S3="aws s3 sync --no-sign-request"                                                                  # pip install awscli
$S3 --endpoint-url https://s3.nexus.mpcdf.mpg.de s3://nisb/base NISB/base                           # NISB; one folder per setting, 0.1 TB each,
                                                                                                    # multichannel 0.7 TB, train_100 1.6 TB
bash downloads/fetch_sources.sh SOURCES                                                             # H01, MICrONS, Hemi-Brain, j0126, LICONN and CREMI, 0.6 TB
python -m downloads.fetch cubes J0126                                                               # j0126 images for NeuronFlow, 0.7 TB; `zarr`: for BANIS
python -m downloads.fetch tissue tissue.h5 && python -m downloads.fetch mask mask.zarr              # j0126 tissue for NeuronFlow and for BANIS
python -m downloads.fetch j0256_cubes J0256                                                         # j0256; JPEG-compressed: 3 grey values off on average
$S3 s3://open-neurodata/funke/zebrafinch/training/ J0126_GT_CUBES --exclude 'checkpoints/*'         # 33 dense j0126 cubes, 3 GB
$S3 --endpoint-url https://s3.nexus.mpcdf.mpg.de s3://nisb-ng/j0126_cotraining SYNTHETIC/seed0       # generated images for the co-training
$S3 --endpoint-url https://s3.nexus.mpcdf.mpg.de s3://nisb-ng/j0251_neuronflow J0251                # j0251 images for training and validation
# curated/val/9: extended by 22 um along the segmentations of two BANIS networks (course and radii), checked by eye by an author
mkdir zebra_finch/skeletons && tar -xJf zebra_finch/skeletons.tar.xz -C zebra_finch/skeletons        # j0126: original, curated; j0256
# our results: ng/j0126_neuronflow, ng/j0256_neuronflow (segmentations), ng/j0256_em (images), ng/j0256_hvcx_skeleton
$S3 --endpoint-url https://s3.nexus.mpcdf.mpg.de s3://nisb-ng/ng/j0256_neuronflow OUT
# a small example for neuronflow.segment: 384 x 512 x 512 voxels of j0256, NF_VOXEL_SIZE=29,11,11
python -c "from downloads.fetch import J0256, layer; import numpy as np
np.save('images.npy', layer(J0256 + 'j0256_em')[5943:6455, 6033:6545, 522:906, 0].read().result().T)"
```

## Main figures

```bash
# All values and panels from the Source Data of the paper; ends with "all values reproduced"
python figures/plot_source_data.py SOURCE_DATA.xlsx OUT

# Fig. 1a, b, d, S8 and Extended Data Figs. 1 and 5 (crop 1244, 1244, 419 of the NISB test cube; VOI and ROC-AUC: Source Data)
python -m voxel_diffusion.generate NISB/base/test/seed101 OUT        # --guidance W; Extended Data Fig. 1: --models voxel_diffusion/liconn, fib25/fib25
# Fig. 1c
python -m neuronflow.generate samples fig1c.png --ckpt runs/dit3d_main/ema.pt --seed 1
# Extended Data Fig. 4b: a gap of 48 sections, here in 128 sections of j0126 (images.npy)
python -m neuronflow.generate sections filled.npy --volume images.npy --missing $(seq -s, 40 87) --dataset j0126 --voxel_size 20,10,10
# Fig. 1e, S7: voxel_diffusion.diffusion.sample with `fixed`, as in restoration/restore.py
# Fig. 2a, b: show_data.py of BANIS on NISB (pip install neuroglancer==2.40.1 dask-image)

# Fig. 2c, Tables S1, S2, S4, S7: base 24.4 +- 1.4 % (S) and 43.0 +- 1.9 % NERL (L); 38 h and longer per run
CMD="python BANIS.py --seed 0 --base_data_path $PWD/NISB --save_path $PWD/RUNS"
# --data_setting: base, pos_guidance, neg_guidance, slice_perturbed, no_touch_thick, touching_thin, liconn, multichannel, train_100
(cd $BANIS && $CMD --data_setting base --n_steps 50000)                                      # S, all settings
(cd $BANIS && $CMD --data_setting base --n_steps 100000 --model_id L --kernel_size 5)        # L
(cd $BANIS && $CMD --data_setting train_100 --n_steps 100000 --model_id B)                   # Fig. 2d: S, B, M, L
python baselines/nisb_subset.py NISB/train_100 NISB/one_cube --cubes 1 --seed 0      # then --data_setting one_cube; --fraction 0.01: Table S3, right
# Fig. 2c, black and hatched bar, Note 2.5: 62.24 % (NeuronFlow), 60.43 % (BANIS-L*: `banis`, fig2c/banis_l_star_nisb.ckpt); 6 and 33 h on an A40
PYTHONPATH=$BANIS python -m nisb.segment_cube predict neuronflow NISB/base/test/seed101 OUT --ckpt fig2c/neuronflow_nisb.pt       # --task i --n_tasks N
PYTHONPATH=$BANIS python -m nisb.segment_cube segment neuronflow NISB/base/test/seed101 OUT        # 200 GB of memory
python -m nisb.score_nodes NISB/base/test/seed101/skeleton.pkl OUT/nodes.npy        # or of our runs: $NF_ROOT/fig2c/{neuronflow,banis_l_star}_test_nodes.npy

# Fig. 3b, d, Extended Data Table 1: NERL 0.7482, no mergers (curated/val: 0.7370); 10 min on a CPU, 70 GB
python -m neuronflow.score $NG/j0126_neuronflow zebra_finch/skeletons/curated/test out.json
# original skeletons (Note 5)
python -m neuronflow.score $NG/j0126_neuronflow zebra_finch/skeletons/original/test out.json --rule two_skeletons
# FFN-c: NERL 0.552, 2 mergers
python -m neuronflow.score https://storage.googleapis.com/j0126-nature-methods-data/GgwKmcKgrcoNxJccKuGIzRnQqfit9hnfK1ctZzNbnuU/ffn_segmentation \
    zebra_finch/skeletons/curated/test out.json
# the same from the weights: 44 H100-hours, then CPU nodes; j0256: NF_DATASET=j0256 NF_RAW_MAG1=J0256/mag1
export NF_OUT=RUN NF_RAW_MAG1=J0126/mag1 NF_RAW_MAG2=J0126/mag2 NF_FFN_TISSUE=tissue.h5
python -m zebra_finch.volumes predict 0 && python -m zebra_finch.volumes work 60 && python -m zebra_finch.volumes solve && python -m zebra_finch.volumes write 40
# Fig. 3c: 70.6 %, without spines 87.8 %
python -m neuronflow.score $NG/j0256_neuronflow zebra_finch/skeletons/j0256/whole out.json --rule two_skeletons
python -m neuronflow.score $NG/j0256_neuronflow zebra_finch/skeletons/j0256/without_spines out.json --rule two_skeletons      # no end branches up to 5 um

# Fig. 3d, random initialisation: validation NERL 47.0 +- 33.1 %, pretrained 79.8 +- 3.4 %; 34 h on 8 GPUs (48 GB: --zero 1 --head_ckpt 1)
python -m training.prepare random_init runs/random_init/ema.pt --seed 0
ARM="--bg 2 --ba 1 --hours 10000 --max_steps 20000"
torchrun --nproc_per_node 8 -m training.final --run runs/random20k --init runs/random_init/ema.pt $ARM
torchrun --nproc_per_node 8 -m training.final --run runs/pretrained20k --init runs/dit3d_inpaint/ema.pt $ARM

# Fig. 3d, BANIS on j0126 labels: 60.2 +- 7.6 % (S), 62.8 +- 7.5 % (L). cotraining/README.md with --synthetic 0 and these biases of seeds 0 to 4,
# selected on the original validation skeletons, counting only segments that hold two or more skeletons as merged; the values are for the curated test
# skeletons with the hull rule
#   S: --bs -0.5 with --bl -0.725, -0.6, -0.525, -0.675, -0.6      L: --bs/--bl -0.6/-0.6, -0.6/-0.6, -0.7/-0.4, -0.6/-0.6, -0.7/-0.4
# Fig. 3d, BANIS-L on five data sets: 66.7 %, 9 mergers; then the watershed of cotraining/README.md with --bs -0.3 --bl -0.4
torchrun --nproc_per_node 8 -m baselines.five_datasets train --run runs/banis_multi          # 88 h; or banis/five_datasets_L/ema.pt
python -m downloads.fetch zarr raw.zarr && export NF_J0126_RAW_ZARR=raw.zarr
python -m baselines.five_datasets init EVAL/aff6.zarr
python -m baselines.five_datasets predict EVAL/aff6.zarr --ckpt banis/five_datasets_L/ema.pt --task 0 --n_tasks 1        # 80 h in all

# Fig. 3e, f, Note 3.5: Dice 0.685, 0.439, 0.475, 0.302, vesicle clouds F1 0.696
# NF_J0126_GT: folder of the ground truth. Public are the 12 cubes of mitochondria, vesicles and clefts: unpack gt_syconn_bird_sj_vc_mi.zip of
# https://structuralneurobiologylab.github.io/SyConn/ into $NF_J0126_GT/cellorganelle_gt; cubes without ground truth are skipped
python -m organelle.predict PRED neuronflow runs/organelle/ema_step002500.pt && python -m organelle.predict PRED unet runs/organelle_unet/model_final.pt
python -m organelle.score PRED out.json neuronflow unet
torchrun --nnodes 2 --nproc_per_node 4 -m organelle.train --run runs/my_organelle --init_net runs/multi_aff/ema.pt --org_dir LABELS --max_steps 2500 \
    --keep_ema_from 2000 --bg 2 --ba 1 --warmup 125 --val_every 125 --zero 1 --head_ckpt 1 --hours 10000
torchrun --nproc_per_node 2 -m organelle.unet --run runs/my_unet --org_dir LABELS
```

## Extended Data and Supplementary Information

```bash
# Extended Data Fig. 2: VOI 0.44 (diffusion), 0.76 (linear), 0.71 (cubic), 0.90 (zeros); 7 h
PYTHONPATH=$BANIS python -m restoration.restore missing OUT --banis banis/j0126/original/syn000/s0.ckpt
# Note 1.1, conditional GAN: VOI 0.245
PYTHONPATH=$BANIS python -m restoration.restore missing OUT --banis banis/j0126/original/syn000/s0.ckpt --method gan
# Extended Data Fig. 3: PSNR 34.03 (diffusion), 33.38 (cubic), 32.46 dB (linear); 3 min
python -m restoration.restore axial OUT
# Extended Data Fig. 6: VOI 1.574 (S), 1.534 (B), 1.449 (M), 1.362 (L); HDF: SOURCES/cremi
export PYTHONPATH=$BANIS          # for these two lines
python -m baselines.cremi prepare HDF DATA && python -m baselines.cremi finetune DATA $NF_ROOT/banis_scaling/banis_s.ckpt RUN --seed 0
python -m baselines.cremi predict DATA RUN/checkpoints/last.ckpt PRED && python -m baselines.cremi evaluate DATA PRED out.json
unset PYTHONPATH
# NISB segmentations: the released cubes; own environment: pip install -r nisb/requirements.txt (Python 3.12); 2 days, 1 TB of memory
python nisb/generate_segmentation.py NISB/base/train/seed0 --setting base --seed 0        # touching_thin, no_touch_thick, liconn; seed: number in the folder name
# Fig. S1
python -m voxel_diffusion.generate NISB/base/train/seed0 OUT/train/seed0 --alternate 768        # 4 days
# Fig. S2: 9.1 % NERL: voxel_diffusion/README.md
# Figs. S3 to S5, Table S5: 22.1 +- 1.7 %, with 10 % synthetic images 33.4 +- 3.2 %: cotraining/README.md; S4: --real_frac F, S5: other --syn_path
# Note 6, Fig. S6a to e: voxel_flow/README.md, trained without the optional affinities. Checkpoints in voxel_flow/:
#   MMD_geo 29.2: six_datasets.ckpt (step 310,000); 12.9: h01.ckpt (92,000); labels from the small latent: h01_bottleneck.ckpt (45,000)
#   VOI 1.08 (segmentation): six_datasets_237500.ckpt, mean of eight draws (--evaluate with eight values of --val_seed)
#   VOI 0.21 (missing sections): mean of the last eight validations of the training, no single checkpoint; six_datasets.ckpt is the closest
# Fig. S6f, g: 22 h and 11 h (--size 256: 45 and 15 min)
python -m voxel_flow.large_volumes cascade $NF_ROOT/voxel_flow/h01_1024/h01_cascade.ckpt OUT.zarr
python -m voxel_flow.large_volumes latent $NF_ROOT/voxel_flow/h01_1024/h01_bottleneck.ckpt OUT.zarr --latent_model $NF_ROOT/voxel_flow/h01_1024/h01_latent.ckpt
# Table S6: MMD_geo 6.2 (NeuronFlow), 4.0 (its j0126-only stage), 10.7 (voxel-space diffusion), 3.6 (autoencoder): means over nine real sets, for the
# reconstructions over the eight sets they were not made from; floor: mean distance of the other eight real sets
python -m generation_metrics.voxel_volumes OUT
NF_SOURCES=SOURCES python -m generation_metrics.volumes OUT && python -m generation_metrics.score OUT out.json
```

## Not included

- j0251 neurons: viewable at https://syconn.esc.mpcdf.mpg.de; the label volume used for training, another version of that segmentation, is not offered as a
  download.
- `organelle.score` reads the original files of the 12 cubes above; all 26 cubes of j0126 and the labels of j0251 are in `organelle_labels/` on Hugging Face
  (HDF5, see its README).
- The 31 further j0256 skeletons of Note 3.4.
- The code that made the images of the NISB settings slice_perturbed and multichannel, and that corrected the j0126 skeletons and fitted their radii.
- Code: MMD_geo in Note 6, Table S3 left (Prodigy), Note 2.3, the ablations of Note 3, the training of the GAN of Note 1.1, renderings (Figs. 2a, 3b, c), and the
  training of the FIB-25 super-resolution, of the models of Fig. S6f, g and of NeuronFlow on NISB.
