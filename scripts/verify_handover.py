"""Check every package file and reproduce six fixed predictions offline on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import CLASSES, RAW
from src.data.archive import digest
from src.data.loaders import LeafImages
from src.data.split import read_partition
from src.models import load_checkpoint
from src.utils.paths import ROOT


def verify_package(folder: Path) -> dict:
    checksums = json.loads((folder / "artifact_checksums.json").read_text())
    for name, expected in checksums.items():
        if digest(folder / name) != expected:
            raise ValueError(f"File changed: {name}")
    checkpoint = folder / "champion" / "champion.pt"
    meta = json.loads((folder / "champion" / "metadata.json").read_text())
    if digest(checkpoint) != meta["checkpoint_sha256"]:
        raise ValueError("Champion digest mismatch")
    if meta["mapping"] != dict(zip(CLASSES, range(3))):
        raise ValueError("Wrong class map")
    model = load_checkpoint(checkpoint)
    if model.get_submodule(meta["target_layer"]) is None:
        raise ValueError("Target module unavailable")
    test = read_partition("test", folder / "manifests", final_evaluation=True)
    selected = test.sort_values("path").groupby("target").head(2)
    if len(selected) != 6:
        raise ValueError("Expected two examples per class")
    for row in selected.itertuples():
        if digest(RAW / row.path) != row.sha256:
            raise ValueError("Raw file mismatch")
    images = LeafImages(selected, meta["profile"])
    inputs = torch.stack([images[i][0] for i in range(len(images))])
    with torch.inference_mode():
        probabilities = model(inputs).softmax(1).numpy()
    all_predictions = pd.read_csv(folder / "results" / "test_predictions.csv")
    expected = all_predictions[all_predictions.run_id == meta["run_id"]].set_index("sample_id").loc[selected.sha256]
    np.testing.assert_array_equal(expected.path, selected.path)
    np.testing.assert_array_equal(probabilities.argmax(1), expected.predicted_index)
    saved = expected[["prob_0", "prob_1", "prob_2"]].to_numpy()
    # GPU cuDNN allowed TF32 convolutions. CPU FP32 differs slightly (see development log).
    np.testing.assert_allclose(probabilities, saved, rtol=0, atol=1e-4)
    return {"verified_files": len(checksums), "run_id": meta["run_id"], "matched_labels": len(selected),
            "device": "cpu", "max_probability_difference": float(np.abs(probabilities - saved).max())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "yasin_handover")
    torch.set_num_threads(2)
    print(json.dumps(verify_package(parser.parse_args().folder), indent=2))
