"""Read back live supplementary evidence and attach the cross-run figures."""
import mlflow
import pandas as pd

from src.data.archive import digest
from src.mlops import URI, read, write
from . import OUT
from .report import FIG


def export():
    client = mlflow.MlflowClient(URI)
    evidence = OUT / "evidence"
    evidence.mkdir(exist_ok=True)
    records, ids = [], {}
    for family in ("ablations", "robustness", "calibration"):
        experiment = "potato-supplementary-" + family
        eid = client.get_experiment_by_name(experiment).experiment_id
        ids[family] = eid
        jobs = {s["run_id"]: s for path in (OUT / family).glob("*/summary.json") for s in [read(path)]}
        runs = client.search_runs([eid], order_by=["attributes.start_time ASC"])
        if {r.info.run_id for r in runs if r.info.status == "FINISHED"} != set(jobs):
            raise ValueError(f"Unexpected completed runs in {experiment}")
        for run in runs:
            rid = run.info.run_id
            if rid in jobs:
                item = jobs[rid]
                if any(digest(OUT/family/run.info.run_name/p) != h for p, h in item["files"].items()):
                    raise ValueError(f"Artifact mismatch {rid}")
                if run.data.params["manifest_sha256"] != item["spec"]["manifest_sha256"]:
                    raise ValueError(f"Manifest mismatch {rid}")
                if family == "ablations":
                    if (len(client.get_metric_history(rid, "val_macro_f1")) != item["epochs"]
                            or run.data.metrics["macro_f1"] != item["macro_f1"]):
                        raise ValueError(f"Metric mismatch {rid}")
                if family == "robustness" and len(client.get_metric_history(rid, "macro_f1")) != 25:
                    raise ValueError(f"Missing conditions {rid}")
                if family == "calibration" and run.data.metrics["ece"] != item["metrics"]["ece"]:
                    raise ValueError(f"Calibration mismatch {rid}")
                files = {a.path for a in client.list_artifacts(rid)}
                if not {"config.json", "protocol.yaml", "summary.json", "environment.json"} <= files:
                    raise ValueError(f"Missing metadata {rid}")
            records.append(dict(experiment=experiment, experiment_id=eid, run_id=rid,
                                name=run.info.run_name, status=run.info.status,
                                start_ms=run.info.start_time, end_ms=run.info.end_time,
                                **{"params."+k: v for k, v in run.data.params.items()},
                                **{"metrics."+k: v for k, v in run.data.metrics.items()}))
    df = pd.DataFrame(records)
    df.to_csv(evidence/"runs.csv", index=False)
    df[["experiment", "experiment_id", "name", "status", "run_id",
        "params.reference_run_id", "params.commit", "params.dirty"]].to_csv(evidence/"index.csv", index=False)
    write(evidence/"experiments.json", ids)
    for family, arm, figures in [("ablations", "imagenet-42", ["convergence", "weighting"]),
                                 ("robustness", "champion", ["heatmap", "severe"])]:
        rid = read(OUT/family/arm/"summary.json")["run_id"]
        for name in figures:
            client.log_artifact(rid, str(FIG/(name+".png")), "comparisons")
    print(ids, df.groupby(["experiment", "status"]).size())


if __name__ == "__main__":
    export()
