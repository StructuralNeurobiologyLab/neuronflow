"""NERL of the BANIS affinities of the j0126 volume; steps: see README.md."""

import argparse
import glob
import itertools
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import zarr

from cotraining.patches import (
    PATCH,
    connected_components,
    Nodes,
    describe,
    grid_of,
    interior,
    match_faces,
    mutex_watershed_patch,
    stitch,
)
from neuronflow.volumes import LEVELS, open_level, write_coarse_levels, write_region

MIN_VOXELS_THRESHOLD, MIN_VOXELS_MWS = 4096, 1000
VOXEL_SIZE, REGION = (9, 9, 20), 1024


def last_layers(src, patch, axes):
    q = np.asarray(zarr.open(src, mode="r")[patch])
    return {(patch, axis): np.take(q, PATCH, axis=1 + axis) for axis in axes}


def shared_layers(patch, layers):
    for lower in itertools.product((0, 1), repeat=3):
        if any(lower):
            axis = lower.index(1)
            layer = layers.get((tuple(p - d for p, d in zip(patch, lower)), axis))
            if layer is not None:
                source = tuple(PATCH if d else slice(1, None) for i, d in enumerate(lower) if i != axis)
                yield (slice(None), *(0 if d else slice(1, None) for d in lower)), layer[(slice(None), *source)]


def threshold_patch(src, patch, box, k, nodes, shared):
    q = np.asarray(zarr.open(src, mode="r")[patch])
    for index, values in shared:
        q[index] = values
    return describe(connected_components(q >= k), box, nodes)


def threshold(args):
    src, out = f"{args.path}/affq.zarr", f"{args.path}/search"
    shape = zarr.open(src, mode="r").attrs["volume_shape"]
    os.makedirs(out, exist_ok=True)
    grid, nodes, layers, trials = grid_of(shape), Nodes(shape), {}, []

    with ProcessPoolExecutor(args.workers) as pool:

        def labels(k):
            path = f"{out}/trial_{k:04d}.npz"
            if not os.path.exists(path):
                if not layers:
                    last = max(grid)
                    jobs = [pool.submit(last_layers, src, p, [a for a in range(3) if p[a] < last[a]]) for p in grid]
                    for job in jobs:
                        layers.update(job.result())
                jobs = {
                    p: pool.submit(threshold_patch, src, p, box, k, nodes.of(p), list(shared_layers(p, layers)))
                    for p, box in grid.items()
                }
                patches = {p: jobs.pop(p).result() for p in grid}
                new_labels, n = stitch(patches, match_faces(patches, pool, filtered=False), MIN_VOXELS_THRESHOLD)
                print(f"threshold {k / 1024:.4f}: {n} segments", flush=True)
                np.savez(path, labels=nodes.labels(patches, new_labels))
            return np.load(path)["labels"]

        lo, hi = 0, 1024
        while hi - lo > 1:
            k = (lo + hi) // 2
            trials.append(dict(thr=k / 1024, **nodes.score(labels(k), "val")))
            print(trials[-1], flush=True)
            lo, hi = (k, hi) if trials[-1]["n_merge"] else (lo, k)
        merge_free = [t for t in trials if not t["n_merge"]]
        if not merge_free:
            raise SystemExit("every threshold merges validation skeletons")
        best = max(merge_free, key=lambda t: t["nerl"])
        test = nodes.score(labels(round(1024 * best["thr"])), "test")
    json.dump(
        dict(src=src, thr=best["thr"], val=best, test=test, trials=trials), open(f"{out}/result.json", "w"), indent=1
    )
    print("test:", test)


def setting(args):
    return f"{args.path}/mws/bs{args.bs:+.3f}_bl{args.bl:+.3f}"


def segment_patch(args, box):
    mask = zarr.open(os.environ["MWS_MASK"], mode="r")
    return mutex_watershed_patch(zarr.open(f"{args.path}/aff6.zarr", mode="r"), box, args.bs, args.bl, mask)


def segment_and_describe(args, box, nodes):
    return describe(segment_patch(args, box), box, nodes)


def volume_shape(args):
    return zarr.open(f"{args.path}/aff6.zarr", mode="r").shape[1:]


def mws(args):
    if "MWS_MASK" not in os.environ:
        sys.exit("MWS_MASK is not set: python -m downloads.fetch mask mask.zarr")
    grid, nodes = grid_of(volume_shape(args)), Nodes(volume_shape(args))
    xs = np.array_split(np.arange(max(grid)[0] + 1), args.n_blocks)[args.block]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {p: pool.submit(segment_and_describe, args, box, nodes.of(p)) for p, box in grid.items() if p[0] in xs}
        patches = {p: job.result() for p, job in jobs.items()}
        pairs = match_faces(patches, pool)
    for p, d in patches.items():
        d["faces"] = {k: v for k, v in d["faces"].items() if (p[0], k) in ((xs[0], "lo0"), (xs[-1], "hi0"))}
    os.makedirs(setting(args), exist_ok=True)
    pickle.dump((patches, pairs), open(f"{setting(args)}/block{args.block:03d}_of{args.n_blocks:03d}.pkl", "wb"))
    print(f"block {args.block}: {len(patches)} patches")


def mws_score(args):
    folder, shape, patches, pairs = setting(args), volume_shape(args), {}, []
    paths = sorted(glob.glob(f"{folder}/block*.pkl"))
    assert len({p.split("_of")[1] for p in paths}) == 1, f"blocks of several --n_blocks in {folder}"
    for path in paths:
        block_patches, block_pairs = pickle.load(open(path, "rb"))
        patches.update(block_patches)
        pairs += block_pairs
    assert patches.keys() == grid_of(shape).keys(), "blocks are missing"
    with ProcessPoolExecutor(args.workers) as pool:
        new_labels, n = stitch(patches, pairs + match_faces(patches, pool), MIN_VOXELS_MWS)
    nodes = Nodes(shape)
    labels = nodes.labels(patches, new_labels)
    scores = {split: nodes.score(labels, split) for split in (("val", "test") if args.test else ("val",))}
    result = dict(bias_short=args.bs, bias_long=args.bl, n_segments=n, **scores)
    json.dump(result, open(f"{folder}/score.json", "w"), indent=1)
    print(result)
    if args.export:
        os.makedirs(f"{folder}/level3", exist_ok=True)
        tables = {p: (patches[p]["ids"], new.astype(np.uint32)) for p, new in new_labels.items()}
        pickle.dump(tables, open(f"{folder}/tables.pkl", "wb"))
        for level in range(len(LEVELS)):
            open_level(f"{folder}/ng", level, shape, VOXEL_SIZE, create=True)


def mws_select(args):
    results = [json.load(open(f)) for f in glob.glob(f"{args.path}/mws/bs*/score.json")]
    best = max((r for r in results if not r["val"]["n_merge"]), key=lambda r: r["val"]["nerl"], default=None)
    json.dump(dict(selected=best, settings=results), open(f"{args.path}/mws/selection.json", "w"), indent=1)
    print("selected:", best)


def regions(args):
    for lo in itertools.product(*(range(0, n, REGION) for n in volume_shape(args))):
        yield lo, f"{setting(args)}/level3/{lo[0]}_{lo[1]}_{lo[2]}.npy"


def write_labels(args, lo, coarse_file, tables):
    shape = volume_shape(args)
    out = np.zeros([min(REGION, n - a) for a, n in zip(lo, shape)], np.uint32)
    for p, (ids, new) in tables.items():
        box = grid_of(shape)[p]
        seg = interior(segment_patch(args, box), box)
        found = np.unique(seg)
        assert np.array_equal(found[found > 0], ids), f"patch {p}: not the segmentation of the label table"
        table = np.zeros(int(found.max()) + 1, np.uint32)
        table[ids] = new
        out[tuple(slice(a - o, b - o) for (a, b), o in zip(box, lo))] = table[seg]
    np.save(coarse_file, write_region(f"{setting(args)}/ng", shape, VOXEL_SIZE, lo, out))


def mws_write(args):
    tables, jobs = pickle.load(open(f"{setting(args)}/tables.pkl", "rb")), []
    for lo, coarse_file in list(regions(args))[args.task :: args.n_tasks]:
        if not os.path.exists(coarse_file):
            inside = {p: t for p, t in tables.items() if tuple(i * PATCH // REGION * REGION for i in p) == lo}
            jobs.append((args, lo, coarse_file, inside))
    with ProcessPoolExecutor(args.workers, get_context("spawn")) as pool:  # tensorstore does not survive a fork
        for _ in pool.map(write_labels, *zip(*jobs)):
            pass


def mws_finish(args):
    write_coarse_levels(
        f"{setting(args)}/ng",
        volume_shape(args),
        VOXEL_SIZE,
        [(lo, np.load(coarse_file)) for lo, coarse_file in regions(args)],
    )


def collect(args):
    from scipy import stats

    def test_nerls(arm):
        files = sorted(glob.glob(f"{args.path}/{arm}/s*/search/result.json"))
        return [100 * json.load(open(f))["test"]["nerl"] for f in files]

    for arm in args.arms:
        x = test_nerls(arm)
        ci = stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        line = f"{arm:24s} n = {len(x)}  {np.mean(x):6.2f} +- {ci:.2f} %   runs " + ", ".join(f"{v:.2f}" for v in x)
        if args.baseline and arm != args.baseline and len(x) > 1:
            test = stats.ttest_ind(x, test_nerls(args.baseline), equal_var=False, alternative="greater")
            line += f"   p = {test.pvalue:.2g}"
        print(line)


if __name__ == "__main__":
    commands = {
        f.__name__.replace("_", "-"): f for f in (threshold, mws, mws_score, mws_select, mws_write, mws_finish, collect)
    }
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=commands)
    p.add_argument("path", help="folder of the run; collect: folder of all runs")
    p.add_argument("--bs", type=float, help="short-range bias")
    p.add_argument("--bl", type=float, help="long-range bias")
    p.add_argument("--block", type=int, default=0, help="mws: number of the part")
    p.add_argument("--n_blocks", type=int, default=1)
    p.add_argument("--test", action="store_true", help="mws-score: also score the test skeletons")
    p.add_argument("--export", action="store_true", help="mws-score: prepare mws-write")
    p.add_argument("--task", type=int, default=0, help="mws-write: number of the process")
    p.add_argument("--n_tasks", type=int, default=1)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--arms", nargs="+")
    p.add_argument("--baseline")
    args = p.parse_args()
    commands[args.command](args)
