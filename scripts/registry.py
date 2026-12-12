"""Register once, then check both model aliases or export the tracking table."""

import argparse

import torch

from src.mlops.registry import register, verify_aliases, export_runs

if __name__ == "__main__":
    torch.set_num_threads(2)
    actions = {"register": register, "verify": verify_aliases, "export": export_runs}
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
