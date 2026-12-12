"""Local tracking and compact reproducibility records."""

import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import mlflow
import torch

from src.data import METRICS
from src.data.archive import digest
from src.data.split import VERSION, PARTS
from src.utils.config import load_config
from src.utils.paths import ROOT, OUTPUTS

URI = load_config()["mlflow"]["tracking_uri"]
REGISTERED = load_config()["mlflow"]["registered_model"]
RESULTS = OUTPUTS / "results"
EVIDENCE = OUTPUTS / "mlflow_evidence"
FREEZE = RESULTS / "selection.json"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def git_info() -> dict:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    try:
        return dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                    branch=git("branch", "--show-current"))
    except (OSError, subprocess.CalledProcessError):
        return dict(commit="unknown", dirty=True)


def environment() -> dict:
    packages = read(METRICS / "environment.json")["packages"]
    return dict(python=platform.python_version(), platform=platform.platform(),
                packages={k: version(k) for k in packages}, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")


def verified_lock() -> dict:
    record = VERSION / "lock.json"
    if digest(record) != "f8a23716a3d0128ad1f7a7769a3217e50abb953b290732c3ac9baa574bdf85c9":
        raise ValueError("Unexpected v1 lock")
    lock = read(record)
    for key in PARTS:
        if digest(VERSION / f"{key}.csv") != lock["sha256"][key]:
            raise ValueError(f"Invalid {key} checksum")
    return lock


def connect(experiment: str) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    mlflow.set_tracking_uri(URI)
    mlflow.set_registry_uri(URI)
    mlflow.set_experiment("potato-" + experiment)
