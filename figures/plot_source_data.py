"""Recomputes the paper's means and intervals from its Source Data files and redraws the quantitative panels."""

import argparse
import glob
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import load_workbook
from scipy import stats

matplotlib.use("Agg")
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("source_data", help="the .xlsx file published with the paper, or a folder of such files")
ap.add_argument("out", help="folder for the PDFs")
args = ap.parse_args()
failed = []


files = [args.source_data] if os.path.isfile(args.source_data) else glob.glob(f"{args.source_data}/*.xlsx")
books = [load_workbook(f, read_only=True, data_only=True) for f in files]


def read(sheet):
    rows = list(next(book[sheet] for book in books if sheet in book.sheetnames).iter_rows(values_only=True))
    return [dict(zip(rows[3], r)) for r in rows[4:] if r[0] is not None]


def runs(row, prefix="run_"):
    keys = [k for k in row if k and k.startswith(prefix) and k[len(prefix) :].isdigit()]
    return np.array([row[k] for k in keys if isinstance(row[k], (int, float))])


def interval(x):
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def check(name, paper, recomputed, tolerance=0.05):
    ok = abs(paper - recomputed) <= tolerance
    failed.extend([] if ok else [name])
    print(f"{'ok  ' if ok else 'FAIL'} {name}: paper {paper:g}, recomputed {recomputed:.3f}")


def label(ax, x, y, legend=True):
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if legend:
        ax.legend(fontsize=6)


def bars(ax, groups, ylabel):
    for i, x in enumerate(groups.values()):
        mean, half = interval(x)
        ax.bar(i, mean, color="0.8", yerr=None if np.isnan(half) else half, capsize=2)
        ax.plot(i + np.linspace(-0.2, 0.2, len(x)), x, "kx", ms=3)
    ax.set_xticks(range(len(groups)), groups, rotation=90, fontsize=6)
    ax.set_ylabel(ylabel)


def curves(ax, rows, x, y, series=None):
    for name in dict.fromkeys(r.get(series) for r in rows):
        chosen = [r for r in rows if r.get(series) == name]
        mean, half = zip(*(interval(runs(r)) for r in chosen))
        ax.errorbar(
            [float(r[x]) for r in chosen], mean, yerr=np.nan_to_num(half), marker="o", ms=3, capsize=2, label=name
        )
    label(ax, x, y, legend=series)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{args.out}/{name}.pdf")
    plt.close(fig)


os.makedirs(args.out, exist_ok=True)

fig, axes = plt.subplots(1, 5, figsize=(18, 4))
rows = read("Fig 2c")
for ax, metric in zip(axes, ("test NERL (%)", "test VOI")):
    bars(ax, {f"{r['Setting']} {r['Model'][-1]}": runs(r) for r in rows if r["Metric"] == metric}, metric)
base = {(r["Model"], r["Metric"]): interval(runs(r)) for r in rows if r["Setting"] == "base"}
check("BANIS-L, base, NERL (%)", 43.039, base["BANIS-L", "test NERL (%)"][0], 0.001)
check("  its 95 % interval", 1.869, base["BANIS-L", "test NERL (%)"][1], 0.001)
check("BANIS-S, base, VOI", 3.460, base["BANIS-S", "test VOI"][0], 0.001)
steps, size, cubes = (read(f"Fig 2d {s}") for s in ("training steps", "model size", "training cubes"))
curves(axes[2], steps, "training steps", "test NERL (%)", "Series")
curves(axes[3], size, "parameters", "test NERL (%)")
curves(axes[4], cubes, "training cubes", "test NERL (%)", "Series")
for ax in axes[2:]:
    ax.set_xscale("log")
check(
    "BANIS-S, 200,000 steps, NERL (%)",
    35.291,
    interval(runs(next(r for r in steps if r["training steps"] == 200000)))[0],
    0.001,
)
check("BANIS-M, NERL (%)", 39.218, interval(runs(size[2]))[0], 0.001)
save(fig, "fig2")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
methods, skeletons = read("Fig 3d bars"), read("Fig 3d per skeleton")
y, low, high = (np.array([r[k] for r in methods], float) for k in ("ERL (um)", "ERL bar low", "ERL bar high"))
axes[0].bar(range(len(y)), y, color="0.8", yerr=[y - low, high - y], capsize=2)
axes[0].set_xticks(range(len(y)), [f"{r['Method']}\n{r['NERL (%)']:.1f} %" for r in methods], rotation=90, fontsize=6)
axes[0].set_ylabel("ERL (um)")
length, erl = (np.array([r[f"NeuronFlow: {k} (um)"] for r in skeletons], float) for k in ("length", "ERL"))


def nerl(i):
    return 100 * (length[i] * erl[i]).sum(-1) / (length[i] ** 2).sum(-1)


sample = nerl(np.random.default_rng(0).integers(0, len(length), (10000, len(length))))
check("NeuronFlow, j0126, NERL (%)", 74.8, nerl(np.arange(len(length))))
check("  lower end of its 95 % bootstrap interval", 69.2, np.percentile(sample, 2.5))
check("  upper end", 79.5, np.percentile(sample, 97.5))
for name, paper in (("BANIS-S (j0126 GT)", 60.2), ("BANIS-L (j0126 GT)", 62.8)):
    row = next(r for r in methods if r["Method"] == name)
    check(f"{name}, NERL (%)", paper, np.mean([row[f"run_{k} NERL (%)"] for k in range(5)]))
dice = {}
for r in read("Fig 3f inset"):
    dice.setdefault(f"{r['class']} {r['model']}", []).append(r["voxel Dice (vesicle clouds: detection F1)"])
dice = {k: np.array([v for v in x if v is not None], float) for k, x in dice.items()}
bars(axes[1], dice, "Dice (vesicle clouds: F1)")
check(
    "mitochondria, organelle head, Dice",
    0.685,
    next(v for k, v in dice.items() if k.startswith("mito NeuronFlow")).mean(),
    0.0005,
)
save(fig, "fig3")

fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
for ax, sheet, ylabel in ((axes[0], "ED Fig 5b", "VOI"), (axes[1], "ED Fig 5c", "ROC-AUC")):
    data = read(sheet)
    for key in filter(None, list(data[0])[1:]):
        ax.plot(
            [float(r["w"]) for r in data], [float(r[key]) for r in data], "o-", ms=3, label=key.split("trained on ")[-1]
        )
    label(ax, "guidance weight w", ylabel)
for row, paper in zip(read("ED Fig 6a"), (1.574, 1.534, 1.449, 1.362)):
    points = [runs(row, k) for k in ("NISB100 NERL (%) run_", "CREMI test VOI run_")]
    (x, x_half), (y, y_half) = map(interval, points)
    line = axes[2].errorbar(x, y, xerr=x_half, yerr=y_half, marker="o", capsize=2, label=row["Model"])
    axes[2].plot(*points, "x", ms=4, color=line[0].get_color())
    check(f"{row['Model']}, CREMI VOI", paper, y, 0.0006)
label(axes[2], "NISB100 NERL (%)", "CREMI VOI")
bars(axes[3], {r["Method"]: np.array([r["PSNR (dB)"]]) for r in read("ED Fig 3")}, "PSNR (dB)")
axes[3].set_ylim(30)
save(fig, "extended_data_figs_3_5_6")

fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
share = read("Supp Fig S3")
curves(axes[0], share, "synthetic share (%)", "test NERL (%)", "Series")
original = {float(r["synthetic share (%)"]): runs(r) for r in share if r["Series"] == "original runs"}
zero, ten = original[0], original[10]
check("co-training, 0 % synthetic, NERL (%)", 22.086, zero.mean(), 0.001)
check("co-training, 10 % synthetic, NERL (%)", 33.438, ten.mean(), 0.001)
check(
    "  one-sided Welch test, p x 10^5",
    5.2,
    1e5 * stats.ttest_ind(ten, zero, equal_var=False, alternative="greater").pvalue,
)
truth = read("Supp Fig S4")
for name in dict.fromkeys(r["Series"] for r in truth):
    points = [
        (runs(r, "ground truth used (% of voxels), run_"), runs(r, "NERL (%), run_"))
        for r in truth
        if r["Series"] == name
    ]
    (line,) = axes[1].plot(*np.transpose([(x.mean(), y.mean()) for x, y in points]), label=name)
    axes[1].plot(*np.concatenate(points, 1), "o", ms=3, color=line.get_color())
label(axes[1], "ground truth used (% of voxels)", "test NERL (%)")
settings = {r["row"]: runs(r, "NERL (%), run ") for r in read("Supp Fig S5")}
bars(axes[2], settings, "test NERL (%)")
check("co-training, own segmentation, NERL (%)", 23.9, settings["our own BANIS segmentation"].mean())
samples = {r["Model"]: runs(r, "samples, seed ") for r in read("Supp Fig S6c")}
bars(axes[3], samples, "MMD_geo")
check("H01-only voxel-space model, MMD_geo", 12.9, samples["H01-only model"].mean())
save(fig, "supplementary_figs_s3_s6")

print("all values reproduced" if not failed else f"{len(failed)} value(s) differ")
sys.exit(bool(failed))
