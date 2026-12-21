"""Read-only model resolution. No training, downloads of base weights or registration."""
from dataclasses import dataclass, field
import os
from pathlib import Path
from threading import RLock
from urllib.parse import urlsplit

import mlflow
import torch

from src.data import CLASSES
from src.data.archive import digest
from src.data.loaders import preprocessing
from src.evaluation.selection import checked_json
from src.mlops import FREEZE, REGISTERED, URI
from src.mlops.registry import load_alias, representative
from src.models import build_model, counts, load_checkpoint, TARGET
from src.utils.paths import ROOT
from . import PROFILES, FIELD_PROFILES
import json

FIELD = ROOT / "outputs/v2"
FINAL = FIELD / "results/final_evaluation/20261221T015214_042057Z"
PINS = {"mobilenetv2": "90b5542820a17adf67028211ac63dc09c4eb057bd0ceda675cebb7ba7e2b732b",
        "efficientnetv2": "7978ad40103c55fff6ac40d132af8d96c87a91734ed7c5545911fb4fadfddeec"}

_REGISTRY_LOCK = RLock()
TRACKING = os.getenv("MLFLOW_TRACKING_URI") or URI


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class Predictor:
    model: torch.nn.Module
    role: str
    profile: str
    device: str
    source: str
    run_id: str
    parameters: int
    notice: str = ""
    lock: object = field(default_factory=RLock)


def selection(role):
    if role in FIELD_PROFILES:
        name = FIELD_PROFILES[role]
        folder = FINAL / "handover" / name
        cfg = json.loads((folder / "config.json").read_text())
        records = json.loads((FIELD / "stage6/registry.json").read_text())
        row = next(r for r in records if r["alias"] == role)
        if (row["profile"] != name or row["checkpoint_sha256"] != PINS[name]
                or cfg["classes"] != ["early_blight", "late_blight", "healthy"]
                or cfg["transforms"]["evaluation"] != str(preprocessing(name, False))):
            raise ValueError("Field model identity mismatch")
        return dict(row, checkpoint=folder / "model.pt", run_id=row["primary_run_id"],
                    mapping=dict(zip(cfg["classes"], range(3))))
    if role not in PROFILES:
        raise ValueError("Unknown model role")
    frozen = checked_json(FREEZE)
    row = representative(frozen, role)
    mapping = dict(zip(CLASSES, range(3)))
    if (frozen["mapping"] != mapping or row["mapping"] != mapping
            or row["profile"] != PROFILES[role] or row["target_layer"] != TARGET[row["profile"]]):
        raise ValueError("Model identity mismatch")
    return row


def registry(role, row, uri):
    if urlsplit(uri).scheme not in ("http", "https"):
        raise ValueError("An existing HTTP tracking server is required")
    address = f"models:/{REGISTERED}@{role}"
    with _REGISTRY_LOCK:
        old = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
        try:
            mlflow.set_tracking_uri(uri)
            mlflow.set_registry_uri(uri)
            client = mlflow.MlflowClient(uri, registry_uri=uri)
            version = client.get_model_version_by_alias(REGISTERED, role)
            meta = mlflow.models.get_model_info(address).metadata
            if (version.tags.get("primary_run_id") != row["run_id"]
                    or meta["primary_run_id"] != row["run_id"]
                    or meta["class_mapping"] != row["mapping"]
                    or meta["checkpoint_sha256"] != row["checkpoint_sha256"]
                    or meta["preprocessing"] != str(preprocessing(row["profile"], False))):
                raise ValueError("Alias metadata mismatch")
            exported = mlflow.pytorch.load_model(address) if role in FIELD_PROFILES else load_alias(role)
            if client.get_model_version_by_alias(REGISTERED, role).version != version.version:
                raise ValueError("Alias changed while loading")
        finally:
            mlflow.set_tracking_uri(old[0])
            mlflow.set_registry_uri(old[1])
    # PT2 graphs lack the original hookable convolution modules. Strictly restore
    # all exported parameters and buffers into the project's native model.
    model = build_model(row["profile"])
    model.load_state_dict(exported.state_dict(), strict=True)
    model.eval()
    with torch.no_grad():
        probe = torch.linspace(-1, 1, 3*224*224).reshape(1, 3, 224, 224)
        torch.testing.assert_close(model(probe), exported(probe), rtol=1e-4, atol=1e-5)
    return model, f"MLflow · @{role} · v{version.version}"


def portable(role, row, override):
    paths = [Path(override)] if override else [
        ROOT / row["checkpoint"], ROOT / "yasin_handover" / role / f"{role}.pt"]
    for path in paths:
        if path.is_file() and digest(path) == row["checkpoint_sha256"]:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if role in FIELD_PROFILES:
                model = build_model(row["profile"])
                model.load_state_dict(saved, strict=True)
                return model, f"Checkpoint · {row['profile']} · epoch {row['epoch']}"
            if saved["profile"] != row["profile"] or saved["run_id"] != row["run_id"]:
                raise ValueError("Wrong training run")
            return load_checkpoint(path), f"Checkpoint · {path.name}"
    raise FileNotFoundError("No matching checkpoint")


def provide(role, device="cpu", mode="auto", uri=None, override=None):
    if mode not in ("auto", "checkpoint", "registry") or role not in (PROFILES | FIELD_PROFILES):
        raise ValueError("Invalid source or alias")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ModelUnavailable("CUDA is unavailable. Select CPU.")
    try:
        row = selection(role)
    except (OSError, ValueError, KeyError, StopIteration) as err:
        if role in FIELD_PROFILES:
            raise ModelUnavailable("Check the Stage 6 registry record and V2 handover configuration.") from err
        raise ModelUnavailable("Restore outputs/results/selection.json and selection.sha256.") from err
    notice = ""
    if mode != "checkpoint":
        try:
            model, source = registry(role, row, uri or TRACKING)
        except Exception as err:
            if mode == "registry":
                raise ModelUnavailable(f"Cannot verify @{role}. Check the existing MLflow server and alias.") from err
            notice = "Registry unavailable or unverifiable. Using the verified local checkpoint."
    if mode == "checkpoint" or notice:
        try:
            model, source = portable(role, row, override or os.getenv(f"POTATOVISION_{role.upper()}"))
        except Exception as err:
            raise ModelUnavailable(
                f"No verified {role} model. Set POTATOVISION_{role.upper()} to the original "
                f"{row['run_id']}.pt or connect the project MLflow server.") from err
    n = counts(model)["parameters"]
    if n != row.get("parameters", n):
        raise ModelUnavailable("Parameter count differs from the frozen record.")
    return Predictor(model.eval().requires_grad_(False).to(device), role, row["profile"],
                     device, source, row["run_id"], n, notice)
