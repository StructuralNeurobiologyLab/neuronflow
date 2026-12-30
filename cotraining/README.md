# BANIS on j0126, with or without generated images

Fig. 3d (BANIS rows), Figs. S3 to S5, Table S5. Run everything in the main folder of this repository.

**1. Install BANIS** (branch j0126-cotraining-slim) **and download the data.** The ground-truth cubes, generated images, NISB and skeletons: section Data of `REPRODUCE.md`.

```bash
git clone https://github.com/StructuralNeurobiologyLab/banis cotraining/banis && git -C cotraining/banis checkout 61ebaca
pip install --no-build-isolation git+https://github.com/funkelab/funlib.evaluate.git@d2852b355910ee8081d0f6edc787c80cb94db909
python -m downloads.fetch zarr raw.zarr        # images
python -m downloads.fetch mask mask.zarr       # voxels to leave out, only for step 5
```

**2. Train.** `--synthetic` is the share of generated images (0: no `--syn_path` needed). NISB gives only the validation loss. BANIS-L: `--model_id L --kernel_size 5`.

```bash
python -m cotraining.train --run_dir RUN --seed 0 --n_steps 100000 --synthetic 0.1 --syn_path SYNTHETIC \
    --real_data_path J0126_GT_CUBES --base_data_path NISB
```

**3. Predict** the affinities of the whole volume. The folder of a run has to be named `EVALS/<name>/s<seed>`.

```bash
EVAL=EVALS/syn010/s0
python -m cotraining.predict_volume init $EVAL --raw raw.zarr --ckpt RUN/checkpoints/last.ckpt --aff6        # --aff6: only for step 5
python -m cotraining.predict_volume predict $EVAL        # several GPUs: --task 0 --n_tasks 8, and so on
python -m cotraining.predict_volume check $EVAL
```

**4. Connected components** (Figs. S3 to S5, Table S5). The threshold is chosen on the validation skeletons.

```bash
python -m cotraining.evaluate threshold $EVAL                                             # result: EVAL/search/result.json
python -m cotraining.evaluate collect EVALS --arms syn000 syn010 --baseline syn000        # mean, 95 % CI and p value over the seeds
```

**5. Mutex watershed** (Fig. 3d). `--bs` and `--bl` are the biases of the short and long affinities. Run the first two commands for every pair; the third one
selects the best pair without a merger. Searched for the paper: BANIS-L all 20 pairs of -0.3, -0.4, -0.5, -0.6, -0.7 and -0.4, -0.6, -0.8, -1.0; BANIS-S 48 to 60 pairs
per run from -0.3 to -0.7 and from -0.4 to -1.4, finer around the best ones. The selected pairs are in `REPRODUCE.md`.

```bash
export MWS_MASK=mask.zarr
python -m cotraining.evaluate mws $EVAL --bs -0.5 --bl -0.6              # 32 processes with up to 11 GB of memory each (--workers)
python -m cotraining.evaluate mws-score $EVAL --bs -0.5 --bl -0.6
python -m cotraining.evaluate mws-select $EVAL
```

**6. Write and score** the segmentation of the selected pair.

```bash
python -m cotraining.evaluate mws-score $EVAL --bs -0.5 --bl -0.6 --export
python -m cotraining.evaluate mws-write $EVAL --bs -0.5 --bl -0.6
python -m cotraining.evaluate mws-finish $EVAL --bs -0.5 --bl -0.6
python -m neuronflow.score $EVAL/mws/bs-0.500_bl-0.600/ng zebra_finch/skeletons/curated/test out.json        # the value of Fig. 3d
```
