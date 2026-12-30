# Segment your own data

Example: a cut-out of j0256 (zebra finch, 29 x 11 x 11 nm), which no model saw in training. Install as in [README.md](README.md).

**Images:** aligned sections, uint8, axes z, y, x, one zarr array or `.npy`; dark membranes, mean about 120 to 155 (otherwise `255 - image` or one common stretch).
Pixels of 8 to 40 nm: do not resample; 4 nm: average 2 x 2.
**Machine:** 24 GB GPU (NeuronFlow 12 min, BANIS-L 5 min per 10⁹ voxels on an A40), then about 10 CPU hours per 10⁹ voxels, 13 GB of memory per process.

```bash
python -c "from downloads.fetch import J0256, layer; import numpy as np
np.save('images.npy', layer(J0256 + 'j0256_em')[5943:6455, 6033:6545, 522:906, 0].read().result().T)"        # the example

python -m neuronflow.run images.npy OUT --voxel_size 29,11,11 --similar_to j0251        # 6 min; OUT/labels.zarr, OUT/ng (Neuroglancer); 0 = no segment
python -m neuronflow.run images.npy OUT_BANIS --voxel_size 29,11,11 --similar_to j0251 --model banis
```

- `--similar_to`: h01 (human), microns (mouse), hemibrain (fly), j0126, j0251 (songbird), liconn (expansion light microscopy); leave it out if nothing fits.
- Too many joins or cuts: `python -m neuronflow.run images.npy OUT2 --voxel_size 29,11,11 --affinities_of OUT --bias_long -0.95` (-0.7 joins more,
  -0.85 is the default, -0.95 cuts more). With a few traced neurites (format: `zebra_finch/skeletons.tar.xz`), compare the settings:
  `python -m neuronflow.score OUT/ng SKELETONS out.json --rule two_skeletons`.
- NeuronFlow or BANIS-L? In the paper NeuronFlow was better on both songbird volumes (NERL 74.8 against 66.7 % on j0126); for other tissue we have no such
  comparison, so try both on a small cut-out.
- Several GPUs: `--gpus 0,1,2`. Very large volumes on a cluster: the steps of `neuronflow/segment.py`.

**Still not good enough:** train on your own labels, "Your own labels" in [training/README.md](training/README.md); BANIS-L from the same blocks:

```bash
export NF_ROOT=$PWD/WEIGHTS        # needs banis/five_datasets_L/ema.pt: there after a run with --model banis
torchrun --nproc_per_node 1 -m baselines.five_datasets train --run runs/own_banis --init banis/five_datasets_L/ema.pt --datasets own --lr 1e-4 --max_steps 600
```

Then `--ckpt WEIGHTS/runs/own/ema.pt` or `--model banis --ckpt WEIGHTS/runs/own_banis/ema.pt`, without `--similar_to`. We tested that this runs, not how much it helps on new data.
