"""Register once, then check both model aliases or export the tracking table."""

import argparse
import os

import torch

from src.mlops.registry import register, verify_aliases, export_runs

if __name__ == "__main__":
    # PT2 exports are CPU-bound. Keep automatic serving-example checks on CPU too.
    os.environ["MLFLOW_DEFAULT_PREDICTION_DEVICE"] = "cpu"
    torch.set_num_threads(2)
    actions = {"register": register, "verify": verify_aliases, "export": export_runs}
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
