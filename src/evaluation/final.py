"""One frozen evaluation campaign with atomic per-checkpoint prediction caches."""


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)

from src.data import CLASSES, RAW
from src.data.archive import digest
from src.data.loaders import make_loader
from src.data.split import read_partition
from src.mlops import FREEZE, RESULTS, connect, read, write
from src.models import load_checkpoint
from src.utils.paths import ROOT
from .selection import verify

PROBS = [f"prob_{i}" for i in range(3)]
MEASURES = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
            "weighted_f1", "roc_auc_ovr", "healthy_precision", "healthy_recall", "healthy_f1"]


def prediction_frame(rows, prob, item):
    if (prob.shape != (len(rows), 3) or not np.isfinite(prob).all()
            or (prob < 0).any() or (prob > 1).any()
            or not np.allclose(prob.sum(axis=1), 1, atol=1e-6)
            or not np.array_equal(np.array(CLASSES)[rows.target], rows.label)
            or rows.sha256.duplicated().any()):
        raise ValueError("Invalid predictions or class order")
    predicted = prob.argmax(axis=1)
    result = pd.DataFrame(dict(sample_id=rows.sha256, path=rows.path, true_index=rows.target,
                               true_label=rows.label, predicted_index=predicted,
                               predicted_label=np.array(CLASSES)[predicted],
                               confidence=prob.max(axis=1), correct=predicted == rows.target))
    result[PROBS] = prob
    for key in ("architecture", "profile", "seed", "run_id"):
        result[key] = item[key]
    return result


def score(frame):
    truth, pred = frame.true_index, frame.predicted_index
    report = classification_report(truth, pred, labels=[0, 1, 2], target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    macro, healthy = report["macro avg"], report[CLASSES[2]]
    values = dict(accuracy=accuracy_score(truth, pred), balanced_accuracy=balanced_accuracy_score(truth, pred),
                  macro_precision=macro["precision"], macro_recall=macro["recall"],
                  macro_f1=macro["f1-score"], weighted_f1=report["weighted avg"]["f1-score"],
                  healthy_precision=healthy["precision"], healthy_recall=healthy["recall"],
                  healthy_f1=healthy["f1-score"])
    if truth.nunique() == 3:
        values["roc_auc_ovr"] = roc_auc_score(truth, frame[PROBS].values, multi_class="ovr", average="macro")
    raw = confusion_matrix(truth, pred, labels=[0, 1, 2])
    normalized = confusion_matrix(truth, pred, labels=[0, 1, 2], normalize="true")
    return values, dict(report=report, raw=raw.tolist(), normalized=normalized.tolist())


def plot_matrix(report, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained")
    labels = ["Early", "Late", "Healthy"]
    for ax, key in zip(axes, ("raw", "normalized")):
        a = np.array(report[key])
        maximum = a.max() if key == "raw" else 1
        ax.imshow(a, cmap="GnBu", vmin=0, vmax=maximum)
        ax.set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels,
               title="Images" if key == "raw" else "Share within true class",
               xlabel="Predicted", ylabel="True")
        for (i, j), value in np.ndenumerate(a):
            ax.text(j, i, str(value) if key == "raw" else f"{value:.1%}", ha="center", va="center",
                    color="white" if value > maximum*.65 else "#132e40")
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.inference_mode()
def predict(item, rows, batch):
    model = load_checkpoint(ROOT / item["checkpoint"], "cuda")
    loader = make_loader(item["profile"], "test", batch_size=batch, final_evaluation=True)
    if [p for p, _ in loader.dataset.samples] != rows.path.tolist():
        raise ValueError("Path mismatch")
    parts, truth = [], []
    for x, y in loader:
        parts.append(model(x.cuda()).softmax(dim=1).cpu().numpy())
        truth.extend(y.tolist())
    if truth != rows.target.tolist():
        raise ValueError("Sample order mismatch")
    return np.concatenate(parts)


def cached_predictions(item, rows, out):
    cache = out / "predictions.csv"
    if not cache.exists():
        probabilities = predict(item, rows, item["batch"])
        frame = prediction_frame(rows, probabilities, item)
        temp = cache.with_suffix(".tmp")
        frame.to_csv(temp, index=False, float_format="%.10g", lineterminator="\n")
        temp.replace(cache)
        cache.chmod(0o444)
    marker = cache.with_suffix(".sha256")
    if marker.exists() and marker.read_text() != digest(cache):
        raise ValueError("Cached predictions changed")
    stored = pd.read_csv(cache)
    frame = prediction_frame(rows, stored[PROBS].to_numpy(), item)
    pd.testing.assert_frame_equal(frame, stored, check_dtype=False, atol=1e-6, rtol=1e-6)
    if not marker.exists():
        marker.write_text(digest(cache))
    return frame


def evaluate():
    frozen = verify()  # Must precede test manifest reading or any model inference.
    connect("final")
    rows = read_partition("test", final_evaluation=True)
    if len(rows) != 323 or any(digest(RAW / r.path) != r.sha256 for r in rows.itertuples()):
        raise ValueError("Test files differ from the sealed inventory")
    reports, results, predictions = {}, [], []
    for row in frozen["runs"]:
        name = f"{row['profile']}-{row['seed']}"
        folder = RESULTS / "final" / name
        folder.mkdir(parents=True, exist_ok=True)
        record = folder / "logged.json"
        frame = cached_predictions(row, rows, folder)
        values, report = score(frame)
        if not record.exists():
            with mlflow.start_run(run_name="final-" + name) as active:
                mlflow.log_params({k: row[k] for k in ("profile", "architecture", "seed", "run_id",
                                                       "checkpoint_sha256", "manifest_sha256")})
                mlflow.set_tag("primary_run_id", row["run_id"])
                mlflow.log_param("selection_sha256", digest(FREEZE))
                mlflow.log_metrics({"test_" + k: v for k,v in values.items()})
                write(folder / "classification.json", report)
                plot_matrix(report, name + " · locked test", folder / "confusion.png")
                mlflow.log_artifacts(str(folder), "test")
                mlflow.log_artifact(str(FREEZE))
            write(record, {"evaluation_run_id": active.info.run_id})
        reports[row["run_id"]] = report
        results.append({**{k: row[k] for k in ("profile", "architecture", "seed", "run_id")},
                        **read(record), **values})
        predictions.append(frame)
        print(name, values)
    table = pd.DataFrame(results)
    table.to_csv(RESULTS / "test_per_seed.csv", index=False)
    summary = table.groupby("profile")[MEASURES].agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(RESULTS / "seed_summary.csv")
    pd.concat(predictions).to_csv(RESULTS / "test_predictions.csv", index=False)
    write(RESULTS / "classification_reports.json", reports)
    print(summary.to_string())
