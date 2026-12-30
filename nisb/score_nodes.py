"""NERL of a NISB cube from the number of the predicted segment at every skeleton node (0: background)."""

import pickle
import sys

import numpy as np
from funlib.evaluate import expected_run_length

graph = pickle.load(open(sys.argv[1], "rb"))
truth = {node: graph.nodes[node]["id"] for node in graph}
for path in sys.argv[2:]:
    predicted = dict(zip(graph, np.load(path)))
    erl, max_erl = (
        expected_run_length(graph, "id", "length", lut, skeleton_position_attributes=["nm_position"])
        for lut in (predicted, truth)
    )
    print(f"{path}: NERL {erl / max_erl:.4f}, ERL {erl / 1000:.1f} um")
