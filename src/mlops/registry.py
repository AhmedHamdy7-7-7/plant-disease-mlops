"""Promote frozen representatives and compare MLflow PT2 predictions with CPU checkpoints."""

import mlflow
import mlflow.pytorch
import pandas as pd
import torch
from mlflow.models import infer_signature

from src.data.loaders import make_loader, preprocessing
from src.evaluation.selection import verify
from src.mlops import REGISTERED, EVIDENCE, RESULTS, FREEZE, connect, write
from src.data.archive import digest
from src.models import load_checkpoint
from src.utils.paths import ROOT

ALIASES = ("champion", "challenger")


def representative(frozen, alias):
    return next(row for row in frozen["runs"] if row["run_id"] == frozen[alias])


def load_alias(alias):
    if alias not in ALIASES:
        raise ValueError(alias)
    return mlflow.pytorch.load_model(f"models:/{REGISTERED}@{alias}")


def register():
    frozen = verify()
    if not (RESULTS / "test_predictions.csv").exists():
        raise RuntimeError("Complete final evaluation first")
    connect("registry")
    client = mlflow.MlflowClient()
    for alias in ALIASES:
        row = representative(frozen, alias)
        existing = [v for v in client.search_model_versions(f"name = '{REGISTERED}'")
                    if v.tags.get("primary_run_id") == row["run_id"]]
        if existing:
            version = existing[0]
        else:
            model = load_checkpoint(ROOT / row["checkpoint"])
            x = next(iter(make_loader(row["profile"], "validation", batch_size=2)))[0]
            with torch.no_grad():
                y = model(x).numpy()
            with mlflow.start_run(run_name=f"register-{alias}-{row['profile']}"):
                mlflow.log_params(dict(primary_run_id=row["run_id"], alias=alias,
                                        selection_sha256=digest(FREEZE), profile=row["profile"],
                                        seed=row["seed"], architecture=row["architecture"]))
                mlflow.log_metric("best_val_macro_f1", row["best_val_macro_f1"])
                info = mlflow.pytorch.log_model(
                    model, name=alias + "-" + row["profile"], serialization_format="pt2",
                    input_example=x.numpy(), signature=infer_signature(x.numpy(), y),
                    pip_requirements=["torch==" + str(torch.__version__).split("+")[0], "numpy"],
                    metadata={"class_mapping": frozen["mapping"], "primary_run_id": row["run_id"],
                              "preprocessing": str(preprocessing(row["profile"], False)),
                              "checkpoint_sha256": row["checkpoint_sha256"]})
                version = mlflow.register_model(info.model_uri, REGISTERED,
                                                tags={"primary_run_id": row["run_id"],
                                                      "profile": row["profile"]})
        client.set_registered_model_alias(REGISTERED, alias, version.version)
        print(alias, version.version)
    verify_aliases()


def verify_aliases():
    frozen = verify()
    connect("registry")
    client = mlflow.MlflowClient()
    data = []
    for alias in ALIASES:
        version = client.get_model_version_by_alias(REGISTERED, alias)
        row = representative(frozen, alias)
        if version.tags["primary_run_id"] != row["run_id"]:
            raise ValueError("Wrong registry source")
        original = load_checkpoint(ROOT / row["checkpoint"])
        registered = load_alias(alias)
        x = next(iter(make_loader(row["profile"], "validation", batch_size=8)))[0]
        with torch.no_grad():
            expected, actual = original(x), registered(x)
        torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-4)
        uri = f"models:/{REGISTERED}@{alias}"
        served = torch.as_tensor(mlflow.pyfunc.load_model(uri).predict(x.numpy()))
        torch.testing.assert_close(expected, served, atol=1e-5, rtol=1e-4)
        if not torch.equal(expected.argmax(1), actual.argmax(1)):
            raise ValueError("Prediction mismatch")
        data.append(dict(name=REGISTERED, version=version.version, alias=alias, source=version.source,
                         registry_run_id=version.run_id, primary_run_id=row["run_id"],
                         profile=row["profile"], architecture=row["architecture"], seed=row["seed"],
                         validation_macro_f1=row["best_val_macro_f1"], matches=len(x),
                         max_logit_error=float((expected-actual).abs().max()),
                         cpu_pyfunc_error=float((expected-served).abs().max())))
    write(EVIDENCE / "registry.json", data)
    pd.DataFrame(data).to_csv(EVIDENCE / "registry.csv", index=False)
    print(data)
    return data


def export_runs():
    connect("registry")
    client = mlflow.MlflowClient()
    ids = {x.experiment_id: x.name for x in client.search_experiments() if x.name.startswith("potato-")}
    runs = mlflow.search_runs(experiment_ids=list(ids), max_results=1000)
    runs.insert(0, "experiment", runs.experiment_id.map(ids))
    runs.to_csv(EVIDENCE / "runs.csv", index=False)
    print(runs.groupby(["experiment", "status"]).size())
    return runs
