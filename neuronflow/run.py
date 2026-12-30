"""Segments a volume with one command, on one machine. For clusters and very large volumes: the steps of segment.py.

python -m neuronflow.run images.npy OUT --voxel_size 40,8,8
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

from huggingface_hub import snapshot_download

from neuronflow.model import DATASETS

MODELS = {
    "neuronflow": ("runs/multi_aff/ema.pt", ["runs/vae_multi_gan/vae_ema.pt"], ["neuronflow.segment", "predict"]),
    "banis": ("banis/five_datasets_L/ema.pt", [], ["baselines.five_datasets", "predict_own"]),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", help="zarr array or .npy file; uint8; z, y, x; dark membranes")
    p.add_argument("out", help="folder for the results: labels.zarr, ng (Neuroglancer)")
    p.add_argument("--voxel_size", required=True, help="nm; z,y,x")
    p.add_argument("--model", choices=MODELS, default="neuronflow")
    p.add_argument("--similar_to", choices=DATASETS, help="training data that the images resemble (default: none)")
    p.add_argument("--bias_long", type=float, default=-0.85, help="-0.7 joins more, -0.95 cuts more (default: -0.85)")
    p.add_argument(
        "--affinities_of", metavar="OUT", help="an earlier result: skips the GPU step, e.g. for another bias"
    )
    p.add_argument("--gpus", default="0", help="for example 0,1,2 (default: 0)")
    p.add_argument("--processes", type=int, default=16, help="13 GB of memory each (default: 16)")
    p.add_argument("--weights", default="WEIGHTS", help="folder; missing files are downloaded (default: WEIGHTS)")
    p.add_argument("--ckpt", help="your own model instead, ema.pt")
    args = p.parse_args()

    ckpt, files, predict = MODELS[args.model]
    env = dict(os.environ, NF_ROOT=args.weights, NF_VOLUME=args.images, NF_VOXEL_SIZE=args.voxel_size, NF_OUT=args.out)
    env.update(NF_BIAS_LONG=str(args.bias_long), NF_CKPT=os.path.abspath(args.ckpt) if args.ckpt else ckpt)
    env.pop("NF_TOKEN", None)
    if args.similar_to:
        env["NF_TOKEN"] = args.similar_to

    def start(*command):
        return subprocess.Popen([sys.executable, "-m", *command], env=env)

    def finish(*processes):
        if any([q.wait() for q in processes]):
            sys.exit("stopped by the error above; the same command continues where it stopped")

    settings = [os.path.abspath(args.images), args.model, args.ckpt, args.voxel_size, args.similar_to, args.bias_long]
    settings_file = f"{args.out}/settings.json"
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(settings_file) and json.load(open(settings_file)) != settings:
        sys.exit(f"{args.out} holds a result with other settings; use a new folder")
    json.dump(settings, open(settings_file, "w"))
    shutil.rmtree(f"{args.out}/claims", ignore_errors=True)  # of an interrupted run
    if args.affinities_of:
        os.makedirs(args.out, exist_ok=True)
        if not os.path.exists(f"{args.out}/aff"):
            os.symlink(os.path.abspath(f"{args.affinities_of}/aff"), f"{args.out}/aff")
    else:
        files = files if args.ckpt else [ckpt, *files]
        if not all(os.path.exists(f"{args.weights}/{f}") for f in files):
            snapshot_download("rieger-fr/neuronflow", local_dir=args.weights, allow_patterns=files)
        finish(*(start(*predict, gpu) for gpu in args.gpus.split(",")))
    finish(start("neuronflow.segment", "work", str(args.processes)))
    finish(start("neuronflow.segment", "solve"))
    finish(start("neuronflow.segment", "write", str(min(args.processes, 12))))


if __name__ == "__main__":
    main()
