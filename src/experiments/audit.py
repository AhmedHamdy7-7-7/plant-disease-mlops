"""Read-only verification of primary artifacts and aliases."""
import mlflow
import torch

from src.data.archive import digest
from src.data.split import VERSION
from src.evaluation.selection import verify
from src.mlops import REGISTERED, RESULTS, URI, read, write
from src.utils.paths import ROOT, OUTPUTS
from . import OUT


def snapshot():
    selection = verify()
    client = mlflow.MlflowClient(URI)
    versions = {}
    for role in ("champion", "challenger"):
        version = client.get_model_version_by_alias(REGISTERED, role)
        if version.tags["primary_run_id"] != selection[role]:
            raise ValueError(role)
        versions[role] = [version.version, selection[role]]
    runs = []
    comparisons = list((RESULTS/"random").glob("*/summary.json"))
    if len(comparisons) != 9:
        raise ValueError("Incomplete random split comparison")
    for path in comparisons:
        record = read(path)
        comparison = client.get_run(record["run_id"])
        if (comparison.info.status != "FINISHED" or comparison.data.params["kind"] != "random"
                or comparison.data.metrics["best_val_macro_f1"] != record["best_val_macro_f1"]):
            raise ValueError(path)
    for row in selection["runs"]:
        run = client.get_run(row["run_id"])
        if (run.info.status != "FINISHED" or
                run.data.metrics["best_val_macro_f1"] != row["best_val_macro_f1"]):
            raise ValueError(row["run_id"])
        runs.append(row["run_id"])
    files = [ROOT / "yasin_handover.zip"]
    for folder in [VERSION, *(OUTPUTS / k for k in
                             ("results", "figures", "checkpoints", "metrics", "mlflow_evidence"))]:
        files.extend(p for p in folder.rglob("*") if p.is_file())
    files.extend(p for p in (ROOT / "notebooks").glob("0[0-8]*.ipynb"))
    return dict(aliases=versions, primary=runs,
                sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)})


if __name__ == "__main__":
    path = OUT / "protected.json"
    state = snapshot()
    print(state["aliases"], len(state["sha256"]), torch.cuda.get_device_name(),
          torch.ones(2, device="cuda").sum().item())
    if path.exists():
        if state != read(path):
            raise ValueError("Protected artifacts changed")
        print("Exact match")
    else:
        write(path, state)
