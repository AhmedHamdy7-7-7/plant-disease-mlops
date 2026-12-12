"""Read-only integration with real MLflow evidence. No synthetic logged data."""

import os

import pytest

pytestmark = pytest.mark.skipif(os.getenv("CHECK_MLFLOW") != "1",
                                reason="Requires local server with completed registry")


def test_real_primary_and_final_runs():
    from src.mlops import FREEZE, URI, mlflow, read
    client = mlflow.MlflowClient(URI)
    for row in read(FREEZE)["runs"]:
        run = client.get_run(row["run_id"])
        assert run.info.status == "FINISHED"
        assert run.data.metrics["best_val_macro_f1"] == row["best_val_macro_f1"]
        assert len(client.get_metric_history(row["run_id"], "val_macro_f1")) == row["epochs"]
        assert client.list_artifacts(row["run_id"], "checkpoint")
    final = client.get_experiment_by_name("potato-final")
    runs = client.search_runs([final.experiment_id], "attributes.status = 'FINISHED'")
    assert {r.data.tags["primary_run_id"] for r in runs} == {r["run_id"] for r in read(FREEZE)["runs"]}
    assert all("test_macro_f1" in run.data.metrics for run in runs)


@pytest.mark.parametrize("alias", ["champion", "challenger"])
def test_alias_matches_checkpoint(alias):
    import torch
    from src.mlops import URI, FREEZE, mlflow, read
    from src.mlops.registry import load_alias, representative
    from src.models import load_checkpoint
    from src.utils.paths import ROOT
    from src.data.loaders import make_loader
    mlflow.set_tracking_uri(URI)
    mlflow.set_registry_uri(URI)
    row = representative(read(FREEZE), alias)
    x = next(iter(make_loader(row["profile"], "validation", batch_size=3)))[0]
    with torch.no_grad():
        torch.testing.assert_close(load_alias(alias)(x), load_checkpoint(ROOT / row["checkpoint"])(x),
                                   atol=1e-5, rtol=1e-4)
