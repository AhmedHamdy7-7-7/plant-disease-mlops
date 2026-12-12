"""Run from the repository root using python -m scripts.run_supplementary."""
import argparse

import torch

from src.evaluation.selection import verify
from src.experiments.ablation import train
from src.experiments.common import protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["train", "inference"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=protocol()["seeds"], default=[42])
    args = parser.parse_args()
    torch.set_num_threads(2)
    selection = verify()
    if args.task == "train":
        for seed in args.seeds:
            train(seed, selection)
    else:
        from src.experiments.inference import evaluate
        evaluate(selection)


if __name__ == "__main__":
    main()
