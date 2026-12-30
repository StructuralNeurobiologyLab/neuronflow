"""Trains the organelle head jointly with NeuronFlow. Options: those of training/final.py and --org_dir."""

from organelle import crops
from training import final

if __name__ == "__main__":
    final.main(crops)
