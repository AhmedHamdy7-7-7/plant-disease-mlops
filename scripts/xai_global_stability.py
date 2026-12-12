from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "outputs" / "figures" / "xai"
METRICS = ROOT / "outputs" / "metrics" / "xai"
FIGURES.mkdir(parents=True, exist_ok=True)
METRICS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from src.data import CLASSES
from src.data.loaders import preprocessing
from src.data.split import read_partition
from src.models import load_checkpoint

PACKAGE = ROOT / "yasin_handover"
metadata = json.loads((PACKAGE / "champion" / "metadata.json").read_text(encoding="utf-8"))
model = load_checkpoint(PACKAGE / "champion" / "champion.pt", device="cpu")
model.eval()
target_layer = model.get_submodule(metadata["target_layer"])
eval_transform = preprocessing(metadata["profile"], train=False)
rows = read_partition("test", PACKAGE / "manifests", final_evaluation=True)
predictions = pd.read_csv(PACKAGE / "results" / "test_predictions.csv")
predictions = predictions.loc[predictions.run_id.eq(metadata["run_id"])].copy()
analysis = rows.merge(predictions, left_on="sha256", right_on="sample_id", suffixes=("_manifest", "_prediction"), validate="one_to_one")
assert len(analysis) == 323
assert analysis.path_manifest.eq(analysis.path_prediction).all()

def open_image(relpath):
    with Image.open(ROOT / "data" / "raw" / relpath) as im:
        return ImageOps.exif_transpose(im).convert("RGB")

def gradcam(image, class_index):
    captured = []
    hook = target_layer.register_forward_hook(lambda module, inputs, output: captured.append(output))
    try:
        with torch.enable_grad():
            x = eval_transform(image).unsqueeze(0)
            logits = model(x)
            activation = captured[-1]
            gradient = torch.autograd.grad(logits[0, class_index], activation)[0]
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = (weights * activation).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
            if not torch.isfinite(cam).all():
                raise ValueError("Non-finite Grad-CAM values")
            span = cam.max() - cam.min()
            if span.item() <= 1e-10:
                return np.zeros((224, 224), dtype=np.float32), logits.detach().softmax(1)[0].numpy(), True
            cam = ((cam - cam.min()) / span).detach().cpu().numpy().astype(np.float32)
            return cam, logits.detach().softmax(1)[0].cpu().numpy(), False
    finally:
        hook.remove()

def spearman(a, b):
    if np.ptp(a) <= 1e-10 or np.ptp(b) <= 1e-10:
        return float("nan")
    return float(spearmanr(a.ravel(), b.ravel()).statistic)

# Aggregate normalized maps over every correctly classified test image in each class.
global_maps = {}
global_counts = {}
constant_counts = {}
correct = analysis.loc[analysis.true_index.eq(analysis.predicted_index)].copy()
for class_index, class_name in enumerate(CLASSES):
    class_rows = correct.loc[correct.true_index.eq(class_index)].sort_values("path_manifest")
    maps = []
    constant_count = 0
    for i, (_, row) in enumerate(class_rows.iterrows(), start=1):
        cam, _, constant = gradcam(open_image(row.path_prediction), class_index)
        if constant:
            constant_count += 1
        maps.append(cam)
        if i % 50 == 0:
            print(f"Global maps: {class_name}: {i}/{len(class_rows)}")
    arr = np.stack(maps)
    global_maps[class_index] = np.mean(arr, axis=0)
    global_counts[class_index] = len(class_rows)
    constant_counts[class_index] = constant_count

fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
for i, ax in enumerate(axes):
    im = ax.imshow(global_maps[i], cmap="inferno", vmin=0, vmax=1)
    ax.set_title(f"{CLASSES[i]} (n={global_counts[i]})")
    ax.axis("off")
fig.colorbar(im, ax=axes, shrink=0.72, label="Mean per-image normalized Grad-CAM")
fig.suptitle("Class-aggregated Grad-CAM on correctly classified test images")
global_fig = FIGURES / "class_aggregated_gradcam.png"
fig.savefig(global_fig, dpi=300, bbox_inches="tight")
plt.close(fig)

pd.DataFrame([
    {"class_index": i, "class": CLASSES[i], "n_correct": global_counts[i], "constant_maps": constant_counts[i]}
    for i in range(len(CLASSES))
]).to_csv(METRICS / "class_aggregated_gradcam_summary.csv", index=False)

# Stability on the nine previously selected correct samples. The target is fixed to the true class.
selected = []
for class_index, class_name in enumerate(CLASSES):
    candidates = correct.loc[correct.true_index.eq(class_index)].sort_values("path_manifest").head(3)
    assert len(candidates) == 3
    for _, row in candidates.iterrows():
        selected.append((class_index, class_name, row))

stability_rows = []
for class_index, class_name, row in selected:
    image = open_image(row.path_prediction)
    base, base_prob, base_constant = gradcam(image, class_index)
    flipped_image = ImageOps.mirror(image)
    flipped, flipped_prob, flipped_constant = gradcam(flipped_image, class_index)
    flipped_back = np.fliplr(flipped).copy()
    brighter_image = ImageEnhance.Brightness(image).enhance(1.06)
    brighter, bright_prob, bright_constant = gradcam(brighter_image, class_index)
    for transformation, cam, probs, constant in [
        ("horizontal_flip_inverted", flipped_back, flipped_prob, flipped_constant),
        ("brightness_plus_6pct", brighter, bright_prob, bright_constant),
    ]:
        stability_rows.append({
            "sample_id": row.sample_id,
            "path": row.path_prediction,
            "true_class": class_name,
            "target_class": class_name,
            "transformation": transformation,
            "spearman_rho": spearman(base, cam),
            "base_target_probability": float(base_prob[class_index]),
            "transformed_target_probability": float(probs[class_index]),
            "base_predicted_class": CLASSES[int(base_prob.argmax())],
            "transformed_predicted_class": CLASSES[int(probs.argmax())],
            "base_constant": base_constant,
            "transformed_constant": constant,
        })

stability = pd.DataFrame(stability_rows)
stability.to_csv(METRICS / "gradcam_stability.csv", index=False)
summary = stability.groupby("transformation").spearman_rho.agg(["count", "mean", "std", "median", "min", "max"]).reset_index()
summary.to_csv(METRICS / "gradcam_stability_summary.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
labels = ["Horizontal flip\n(inverse aligned)", "Brightness +6%"]
groups = [stability.loc[stability.transformation.eq(k), "spearman_rho"].dropna().to_numpy() for k in ["horizontal_flip_inverted", "brightness_plus_6pct"]]
bp = ax.boxplot(groups, tick_labels=labels, showmeans=True, patch_artist=True)
for patch, color in zip(bp["boxes"], ["#227c72", "#d47a32"]):
    patch.set_facecolor(color)
    patch.set_alpha(0.65)
for i, values in enumerate(groups, start=1):
    ax.scatter(np.full(len(values), i), values, color="#172b4d", s=20, zorder=3)
ax.set_ylabel("Spearman correlation of normalized maps")
ax.set_ylim(-1.05, 1.05)
ax.set_title("Grad-CAM input stability on nine correct test images")
ax.grid(axis="y", alpha=0.25)
stability_fig = FIGURES / "gradcam_stability.png"
fig.savefig(stability_fig, dpi=300, bbox_inches="tight")
plt.close(fig)

print("GLOBAL MAP SUMMARY")
print(pd.read_csv(METRICS / "class_aggregated_gradcam_summary.csv").to_string(index=False))
print("STABILITY SUMMARY")
print(summary.to_string(index=False))
print("PREDICTION FLIPS BY TRANSFORMATION")
stability["prediction_flipped"] = stability.base_predicted_class.ne(stability.transformed_predicted_class)
print(stability.groupby("transformation").prediction_flipped.agg(["sum", "count"]).to_string())
print("GLOBAL_FIG", global_fig)
print("STABILITY_FIG", stability_fig)
