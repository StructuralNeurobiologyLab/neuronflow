# Training NeuronFlow

`torchrun --nproc_per_node G -m training.X --run runs/NAME ...`; the same command resumes a run. Use new names, not those of the released runs.

| Stage | Command and settings of the paper |
|---|---|
| 0. j0126 blocks (`NF_RAW_MAG1`) | `python -m training.prepare j0126 NAME` for `test_block`, `vae_blocks`, `dit_blocks` |
| 1. autoencoder, 4 GPUs | `autoencoder --stage rec --max_steps 35998` |
| 2. its decoder | `autoencoder --stage gan --init runs/vae3d_rec/vae_ema.pt --lr 3e-5 --max_steps 63451` |
| 3. latents | `python -m training.prepare latents NAME`, then with `--part g/4` per GPU, then with `--stats` |
| 4. transformer, 4 GPUs | `transformer --max_steps 95803`; the first 20,489 steps with `--sources vae_blocks`, the first 2,849 of them with `--nvar 2`. DINOv2 ViT-B/14: repository in `NF_ROOT/weights/dinov2_repo`, `dinov2_vitb14_pretrain.pth` in `NF_ROOT/weights` |
| 5. inpainting, 3 GPUs | `transformer --inpainting --init runs/dit3d_main/ema.pt --lr 5e-5 --warmup 200 --ema 0.999 --max_steps 5804`, from step 87,558 of stage 4 |
| 6. labelled blocks (`NF_SOURCES`, `NF_MULTI`) | `python -m training.prepare blocks DATASET train\|val LEVEL N`, N = 256, 96, 24 (train) and 16, 8, 4 (val) at levels 1, 2, 4; `python -m training.prepare stretch $NF_MULTI/microns_{train,val}_L{1,2,4}.npy` |
| 7a. autoencoder, 8 GPUs | `autoencoder --stage multi --init runs/vae3d_gan/vae_ema.pt --gan_w 0 --lr 3e-5 --warmup 500 --max_steps 6661` |
| 7b. with a discriminator | `autoencoder --stage multi --init runs/vae_multi_rec/vae_ema.pt --lr 3e-5 --warmup 500 --d_warmup 300 --max_steps 16262`; trains the encoder too (learning rate 1e-5). The discriminator starts from `runs/vae3d_gan/disc.pt` (on Hugging Face): a copy of `last.pt` of stage 2, of which only `disc` is read |
| 7c. latents | as stage 3 with `--multi --nvar 4 --vae runs/vae_multi_gan/vae_ema.pt`, NAME = `<dataset>_<split>_L<level>` |
| 8. NeuronFlow, 8 GPUs (80 GB) | `final --init runs/dit3d_inpaint/ema.pt --max_steps 57445`; first with `--bg_rep 0 --max_steps 13951`, then the same `--run` without `--bg_rep 0` |

**Your own labels** in `$NF_SOURCES/own_{train,val}/{img,seg}.zarr` (`NF_SOURCES`: `$NF_ROOT/sources` if not set) (x, y, z; 0 = unlabelled) with `meta.json` (`{"shape": [x, y, z], "resolution_nm": [x, y, z]}`),
on one 48 GB GPU: 1.3 h for the latents of 96 blocks (48 s per block), then 0.6 h of training. `--gap` separates neurons that touch in the labels; without it the model merges neurons.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NF_ROOT=$PWD/WEIGHTS        # WEIGHTS: filled by neuronflow.run or `hf download`
python -m training.prepare blocks own train 1 96 --gap && python -m training.prepare blocks own val 1 2
L="python -m training.prepare latents own_train_L1 --multi --nvar 4 --vae runs/vae_multi_gan/vae_ema.pt" && $L && $L --part 0/1
torchrun --nproc_per_node 1 -m training.final --run runs/own --init_net runs/multi_aff/ema.pt --datasets own --head_ckpt 1 --bg 1 --ba 1 \
    --warmup 50 --max_steps 600        # then segment with NF_CKPT=runs/own/ema.pt
```
