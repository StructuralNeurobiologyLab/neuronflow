# NeuronFlow

Segments neurons in volume microscopy images, also of data sets without labels, and generates such images. Results in Neuroglancer:
[j0126](https://neuroglancer-demo.appspot.com/#!https://s3.nexus.mpcdf.mpg.de/nisb-ng/ng/j0126_neuronflow.json), [j0256](https://neuroglancer-demo.appspot.com/#!https://s3.nexus.mpcdf.mpg.de/nisb-ng/ng/j0256_neuronflow.json), [figures](figures/neuroglancer_views.md). Commands for every figure and all data: [REPRODUCE.md](REPRODUCE.md).

**Your own data, step by step, with NeuronFlow or BANIS: [OWN_DATA.md](OWN_DATA.md)**

```bash
mamba env create -f environment.yaml && mamba activate neuronflow        # 6 min; Linux, NVIDIA driver 580 or newer
python -m neuronflow.test_segment                                        # demo, no GPU, 4 GB of memory: prints OK after 1 to 3 min
python -m neuronflow.run images.zarr OUT --voxel_size 40,8,8             # segmentation; uint8 zarr or .npy; z, y, x; nm; GPU with 24 GB;
                                                                         # 1,024³ voxels: about 35 min with 30 processes; the weights are downloaded

NF_ROOT=WEIGHTS python -m neuronflow.generate samples new.png --dataset h01 --voxel_size 33,8,8        # 32 GB GPU; with --n 1: 21 GB
python -m neuronflow.score SEGMENTATION SKELETONS out.json               # NERL
```

- `neuronflow/`: segmentation (`run.py`), generation, score; `zebra_finch/`: whole volumes of j0126 and j0256
- `training/`: training, also on your own labels; `organelle/`: organelles
- `voxel_diffusion/`: images for a given segmentation, also for your own data; `restoration/`: missing and thick sections
- `nisb/`, `baselines/`, `cotraining/`: benchmark (NISB) and BANIS, our convolutional baseline; `voxel_flow/`, `generation_metrics/`: Supplementary Note 6, Table S6

Licence of the code: MIT (parts marked in the code: Apache 2.0). Models: CC BY 4.0; trained on NISB: CC BY-SA 4.0; on FIB-25: CC BY-NC ([list](https://huggingface.co/rieger-fr/neuronflow/blob/main/MODELS.md)).
The original j0126 skeletons are from Januszewski et al. (2018).

```bibtex
@article{rieger2026neuronflow,
  title   = {NeuronFlow: Volumetric image generation and segmentation for connectomics},
  author  = {Rieger, Franz and Urbanov{\'a}, Zuzana and L{\u{a}}c{\u{a}}tu{\c{s}}u, Ana-Maria and Mancu, Andrei and Kornfeld, Joergen M. R.},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.30.777319}
}
```
