"""Test of segment.py without weights or a GPU, on the true affinities of four objects."""

import os
import tempfile

import numpy as np
import torch
import zarr

from neuronflow import model, segment

SHAPE, VOXEL_SIZE = (90, 150, 300), (8, 8, 8)


class TrueAffinities:
    def __init__(self, ckpt, device):
        pass

    def embed(self, dataset, voxel_size):
        assert dataset is None and voxel_size == VOXEL_SIZE

    def predict(self, image, embedding):
        out = torch.zeros((1, model.N_AFFINITIES, *image.shape[1:]))
        for c, (z, y, x) in enumerate(model.offsets(VOXEL_SIZE)):
            _, Z, Y, X = image.shape
            same = image[0, z:, y:, x:] == image[0, : Z - z, : Y - y, : X - x]
            out[0, c, : Z - z, : Y - y, : X - x] = torch.from_numpy(same).float()
        return out


if __name__ == "__main__":
    objects = np.ones(SHAPE, np.uint8)
    objects[:, :, 90:], objects[:, :, 200:], objects[40:60, 60:100] = 2, 3, 4
    with tempfile.TemporaryDirectory() as folder:
        np.save(f"{folder}/image.npy", objects * 50)
        os.environ.update(NF_OUT=folder, NF_VOLUME=f"{folder}/image.npy", NF_VOXEL_SIZE="8,8,8")
        os.environ.pop("NF_TOKEN", None)
        model.NeuronFlow = TrueAffinities
        run = segment.Segmentation(segment.Volume())
        padded = run.volume.read((-20, -20, -20), [n + 20 for n in SHAPE])
        assert np.array_equal(padded, np.pad(objects * 50, 20, "reflect"))
        run.predict(0)
        run.work(2)
        run.solve()
        run.write(1)
        found = zarr.open_array(f"{folder}/labels.zarr", mode="r")[:]
    pairs = np.unique(np.stack([objects.ravel(), found.ravel()]), axis=1)
    assert found.shape == SHAPE and pairs.shape[1] == 4 and len(set(pairs[1])) == 4 and pairs[1].all(), pairs
    print("OK")
