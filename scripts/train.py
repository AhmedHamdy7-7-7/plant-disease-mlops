"""Run GPU benchmarks, ordered primary matrix or the isolated diagnostic."""

import argparse
import gc

import mlflow
import pandas as pd
import torch

from src.data.archive import digest
from src.mlops import RESULTS, URI, FREEZE, read, write
from src.training.run import run
from src.utils.config import PROFILES, load_config
from src.utils.paths import ROOT


def benchmark():
    for batch in (16, 8, 4):
        try:
            records = []
            for profile in PROFILES:
                run(profile, 42, batch, "benchmark")
                frame = pd.read_csv(RESULTS / "benchmark" / f"{profile}-42" / str(batch) / "history.csv")
                frame["profile"] = profile
                frame["batch"] = batch
                records.append(frame)
            table = pd.concat(records)
            table.to_csv(RESULTS / "benchmarks.csv", index=False)
            print(table.to_string(index=False))
            write(RESULTS / "batch.json", {"batch": batch})
            return
        except torch.cuda.OutOfMemoryError:
            print("CUDA OOM at", batch, "retrying all benchmarks at smaller batch", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    raise RuntimeError("No feasible batch")


def matrix(kind):
    batch = read(RESULTS / "batch.json")["batch"]
    mlflow.set_tracking_uri(URI)
    for seed in load_config()["training"]["seeds"]:
        for profile in PROFILES:
            path = RESULTS / kind / f"{profile}-{seed}" / "summary.json"
            if path.exists():
                item = read(path)
                if (digest(ROOT / item["checkpoint"]) != item["checkpoint_sha256"]
                        or item["batch"] != batch or mlflow.get_run(item["run_id"]).info.status != "FINISHED"):
                    raise ValueError(f"Review inconsistent existing result {path}")
                print("Reusing completed", path)
                continue
            run(profile, seed, batch, kind)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["benchmark", "primary", "random"])
    args = parser.parse_args()
    if FREEZE.exists():
        raise RuntimeError("Selection frozen")
    torch.set_num_threads(2)
    if args.mode == "benchmark":
        benchmark()
    else:
        matrix(args.mode)
