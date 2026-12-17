"""Write a random image order in which no sentence keeps its own image."""

import argparse
from pathlib import Path

import numpy as np


def derangement(n, seed):
    """Random permutation without fixed points (the procedure of the DCA runs)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    while True:
        fixed = [i for i in range(n) if order[i] == i]
        if not fixed:
            return order
        for i in fixed:
            j = rng.integers(n)
            order[i], order[j] = order[j], order[i]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, help=".npy features; only their number is used")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    n = len(np.load(args.features, mmap_mode="r"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output, derangement(n, args.seed), fmt="%d")


if __name__ == "__main__":
    main()
