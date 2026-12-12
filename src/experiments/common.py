from pathlib import Path

import mlflow
import numpy as np
import yaml
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.data.archive import digest
from src.data.split import VERSION
from src.mlops import connect, environment, git_info, read, write
from src.utils.paths import CONFIGS
from . import OUT, LABEL

PLAN = CONFIGS / "supplementary/protocol.yaml"
NAMES = ["early", "late", "healthy"]


def protocol(path=PLAN):
    cfg = yaml.safe_load(path.read_text())
    if (cfg["seeds"] != [42, 123, 2026] or set(cfg["end_to_end"]) != {"epochs", "lr"}
            or type(cfg["end_to_end"]["epochs"]) is not int or cfg["end_to_end"]["epochs"] < 1
            or not 0 < cfg["end_to_end"]["lr"] < 1 or cfg["bins"] != 10
            or set(cfg["levels"]) != set("dark bright contrast blur noise jpeg rotation resolution".split())
            or any(len(v) != 3 or min(v) <= 0 for v in cfg["levels"].values())
            or any(not 0 <= x <= 1 for x in cfg["thresholds"])):
        raise ValueError("Invalid supplementary protocol")
    return cfg


def scores(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(3), zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(3))
    if cm.sum() != len(y) or not cm.sum(axis=1).all():
        raise ValueError("Class coverage")
    return dict(accuracy=float(cm.trace()/len(y)), balanced_accuracy=float(r.mean()),
                macro_f1=float(f.mean()), majority_f1=float(f[:2].mean()),
                **{name+"_"+metric: float(v) for name, *vals in zip(NAMES, p, r, f)
                   for metric, v in zip(["precision", "recall", "f1"], vals)})


def folder(family, name):
    if family not in ("ablations", "robustness", "calibration") or not name.isascii() or not name.replace("-", "").isalnum():
        raise ValueError("Invalid output")
    path = OUT / family / name
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("Unsafe output")
    return path


def completed(path, spec):
    done = path / "summary.json"
    if done.exists():
        item = read(done)
        if (item["spec"] != spec or mlflow.get_run(item["run_id"]).info.status != "FINISHED"
                or any(digest(path / p) != h for p, h in item["files"].items())):
            raise ValueError(f"Resume mismatch at {path}")
        return item


def execute(family, name, params, work):
    connect("supplementary-" + family)
    path = folder(family, name)
    spec = dict(**params, family=family, scope=LABEL, protocol_sha256=digest(PLAN),
                manifest_sha256=digest(VERSION / "lock.json"))
    prior = completed(path, spec)
    if prior:
        print("Verified and skipped", name, flush=True)
        return prior
    with mlflow.start_run(run_name=name) as run:
        rid = run.info.run_id
        out = path / rid
        out.mkdir(parents=True)
        env = environment()
        git = git_info()
        mlflow.log_params({**spec, **git, "gpu": env["gpu"]})
        mlflow.log_artifact(str(PLAN))
        mlflow.log_dict(env, "environment.json")
        write(out / "config.json", spec)
        result = work(out, rid)
        mlflow.log_artifacts(str(out))
        item = dict(spec=spec, git=git, run_id=rid, **result,
                    files={p.relative_to(path).as_posix(): digest(p) for p in out.iterdir() if p.is_file()})
        mlflow.log_dict(item, "summary.json")
    write(path / "summary.json", item)
    print(name, rid, flush=True)
    return item
