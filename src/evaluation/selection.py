"""Select solely from completed primary validation records before testing."""

from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd

from src.data import CLASSES
from src.data.archive import digest
from src.data.split import VERSION
from src.mlops import RESULTS, FREEZE, connect, git_info, read, verified_lock, write
from src.utils.config import PROFILES, load_config
from src.utils.paths import ROOT

POLICY = ("Rank by mean best validation macro-F1, fewer parameters then profile. "
          "Represent each profile by highest validation macro-F1, lowest seed on ties. "
          "Use argmax over logits in the fixed three-class order.")
COLUMNS = ["profile", "architecture", "seed", "run_id", "parameters", "checkpoint_bytes",
           "duration_s", "best_val_macro_f1", "best_val_accuracy", "best_epoch", "best_stage",
           "epochs", "peak_allocated_mib", "shared_groups"]


def rank(frame: pd.DataFrame) -> pd.DataFrame:
    """Seed dispersion uses sample standard deviation. No test columns are used."""
    expected = {(p, s) for p in PROFILES for s in load_config()["training"]["seeds"]}
    if (len(frame) != len(expected) or set(zip(frame.profile, frame.seed)) != expected
            or frame.run_id.duplicated().any() or frame.best_val_macro_f1.isna().any()):
        raise ValueError("Need nine distinct primary runs")
    order = frame.sort_values(["best_val_macro_f1", "seed"], ascending=[False, True])
    reps = order.drop_duplicates("profile").set_index("profile")
    summary = frame.groupby("profile").agg(
        val_f1_mean=("best_val_macro_f1", "mean"), val_f1_sd=("best_val_macro_f1", "std"),
        val_accuracy_mean=("best_val_accuracy", "mean"), val_accuracy_sd=("best_val_accuracy", "std"),
        training_seconds=("duration_s", "sum"), parameters=("parameters", "first"),
        checkpoint_bytes=("checkpoint_bytes", "mean"))
    summary["representative"] = reps.run_id
    summary["seed"] = reps.seed
    summary["representative_val_f1"] = reps.best_val_macro_f1
    return summary.reset_index().sort_values(["val_f1_mean", "parameters", "profile"],
                                               ascending=[False, True, True], ignore_index=True)


def records(kind="primary"):
    items = []
    batch = read(RESULTS / "batch.json")["batch"]
    for profile in PROFILES:
        cfg = load_config(profile)
        cfg["runtime"]["batch_size"] = batch
        for seed in cfg["training"]["seeds"]:
            folder = RESULTS / kind / f"{profile}-{seed}"
            item = read(folder / "summary.json")
            history = pd.read_csv(folder / "history.csv", float_precision="round_trip")
            peak = history.loc[history.val_macro_f1.idxmax()]
            if (item["kind"] != kind or item["profile"] != profile or item["seed"] != seed
                    or item["batch"] != batch or read(folder / "config.json") != cfg
                    or digest(folder / "config.json") != item["config_sha256"]
                    or item["best_epoch"] != peak.epoch or item["best_val_macro_f1"] != peak.val_macro_f1
                    or digest(ROOT / item["checkpoint"]) != item["checkpoint_sha256"]
                    or (kind == "primary" and item["manifest_sha256"] != digest(VERSION / "lock.json"))):
                raise ValueError(f"Run integrity failure: {folder}")
            items.append(item)
    return items


def freeze():
    if FREEZE.exists():
        raise FileExistsError("Selection already sealed")
    connect("selection")
    lock = verified_lock()
    items = records()
    for row in items:
        tracked = mlflow.get_run(row["run_id"])
        if (tracked.info.status != "FINISHED" or tracked.data.params["kind"] != "primary"
                or tracked.data.metrics["best_val_macro_f1"] != row["best_val_macro_f1"]):
            raise ValueError("MLflow record mismatch")
    frame = pd.DataFrame(items)[COLUMNS]
    table = rank(frame)
    print(table.to_string(index=False))
    frame.to_csv(RESULTS / "validation_per_seed.csv", index=False)
    table.to_csv(RESULTS / "validation_ranking.csv", index=False)
    configs = {p: read(RESULTS / "primary" / f"{p}-42" / "config.json") for p in PROFILES}
    selection = dict(policy=POLICY, git=git_info(), created_utc=datetime.now(timezone.utc).isoformat(),
                     split=lock, mapping=dict(zip(CLASSES, range(3))), configs=configs, runs=items,
                     ranking=table.to_dict("records"), champion=table.representative.iloc[0],
                     challenger=table.representative.iloc[1],
                     source_hashes={p: digest(ROOT / p) for p in
                                    ("src/data/loaders.py", "src/models/__init__.py",
                                     "src/evaluation/selection.py", "src/evaluation/final.py")})
    write(FREEZE, selection)
    signature = FREEZE.with_suffix(".sha256")
    signature.write_text(digest(FREEZE))
    for file in [FREEZE, signature, *(ROOT / r["checkpoint"] for r in items)]:
        file.chmod(0o444)
    verify()
    with mlflow.start_run(run_name="freeze-primary-validation"):
        for path in (FREEZE, signature, RESULTS / "validation_ranking.csv", RESULTS / "validation_per_seed.csv"):
            mlflow.log_artifact(str(path))
        mlflow.log_params({k: selection[k] for k in ("champion", "challenger", "policy")})


def checked_json(path: Path):
    if digest(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Frozen file changed")
    return read(path)


def verify():
    frozen = checked_json(FREEZE)
    if frozen["split"] != verified_lock() or frozen["mapping"] != dict(zip(CLASSES, range(3))):
        raise ValueError("Dataset version mismatch")
    for path, checksum in frozen["source_hashes"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Changed frozen source: {path}")
    if records() != frozen["runs"]:
        raise ValueError("Training results changed")
    ranking = rank(pd.DataFrame(frozen["runs"]))
    if ranking.representative.tolist()[:2] != [frozen["champion"], frozen["challenger"]]:
        raise ValueError("Changed promotion policy")
    return frozen
