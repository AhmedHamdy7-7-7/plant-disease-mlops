"""Pre-test diagnostics, promotion and the explicit test boundary."""

import argparse
from time import perf_counter

import mlflow
import numpy as np
import pandas as pd
import torch

from src.data import CLASSES
from src.data.loaders import make_loader
from src.evaluation.selection import freeze, records, COLUMNS, rank
from src.evaluation.final import evaluate
from src.mlops import RESULTS, FREEZE, connect, read
from src.models import load_checkpoint
from src.utils.paths import ROOT


@torch.inference_mode()
def latency():
    """Batch-one GPU forward only, already-resident input, FP32, synchronized."""
    rows = records()
    times = []
    for rep in rank(pd.DataFrame(rows)).representative:
        item = next(r for r in rows if r["run_id"] == rep)
        model = load_checkpoint(ROOT / item["checkpoint"], "cuda")
        x = next(iter(make_loader(item["profile"], "validation", batch_size=1)))[0].cuda()
        for _ in range(20):
            model(x)
        torch.cuda.synchronize()
        samples = []
        for _ in range(100):
            start = perf_counter()
            model(x)
            torch.cuda.synchronize()
            samples.append(1000 * (perf_counter() - start))
        times.append(dict(profile=item["profile"], run_id=rep, device=torch.cuda.get_device_name(),
                          batch=1, precision="FP32", warmup=20, repeats=100,
                          median_ms=np.median(samples), p95_ms=np.percentile(samples, 95)))
    table = pd.DataFrame(times)
    table.to_csv(RESULTS / "latency.csv", index=False)
    print(table)


def compare():
    """Paired differences against identical grouped primary fits. No refitting."""
    if FREEZE.exists():
        raise RuntimeError("Comparison must precede freeze")
    tables = []
    for kind in ("primary", "random"):
        for row in records(kind):
            path = RESULTS / kind / f"{row['profile']}-{row['seed']}"
            report = read(path / "validation_report.json")
            tables.append({**{k: row[k] for k in COLUMNS}, "kind": kind, **{
                f"{i}_{metric}": report[label][metric] for i, label in enumerate(CLASSES)
                for metric in ("precision", "recall", "f1-score", "support")}})
    table = pd.DataFrame(tables)
    table.to_csv(RESULTS / "protocols.csv", index=False)
    pivot = table.pivot(index=["profile", "seed"], columns="kind",
                        values=["best_val_accuracy", "best_val_macro_f1", "shared_groups"])
    diff = pivot.xs("random", axis=1, level=1) - pivot.xs("primary", axis=1, level=1)
    diff.to_csv(RESULTS / "random_minus_grouped.csv")
    print(diff)
    connect("diagnostic")
    with mlflow.start_run(run_name="paired-random-minus-grouped"):
        for path in ["protocols.csv", "random_minus_grouped.csv"]:
            mlflow.log_artifact(str(RESULTS / path))


if __name__ == "__main__":
    torch.set_num_threads(2)
    tasks = {"freeze": freeze, "final-test": evaluate, "latency": latency, "compare": compare}
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=list(tasks))
    tasks[parser.parse_args().action]()
