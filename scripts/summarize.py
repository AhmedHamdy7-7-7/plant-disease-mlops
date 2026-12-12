"""Build the handover tables and figures entirely from saved results."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data import CLASSES
from src.data.archive import digest
from src.mlops import RESULTS as R, FREEZE, read, write

DISPLAY = {"baseline": "Scratch CNN", "mobilenetv2": "MobileNetV2", "efficientnetv2": "EfficientNetV2-B0"}


def compare_plot(table):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, col, title in zip(axes, ["val_f1", "macro_f1"], ["Validation", "Locked test"]):
        for i, row in table.iterrows():
            value = row[col + "_mean"]
            spread = row["val_f1_sd" if col == "val_f1" else "macro_f1_std"]
            ax.errorbar(value, i, xerr=spread, capsize=5, fmt="o",
                        color=["#097268", "#2C598D", "#B35528"][i], ms=8)
            ax.text(value, i - .19, f"{value:.4f}", ha="center", fontsize=9)
        ax.set(yticks=[0,1,2], yticklabels=table.profile.map(DISPLAY), xlabel="Macro-F1",
               title=title, ylim=(2.6, -.6))
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.set_xlim(.94, 1.01)
    fig.suptitle("Three training seeds   /   mean and sample standard deviation")
    fig.savefig(R / "comparison.png", dpi=165)
    plt.close(fig)


def summarize():
    frozen = read(FREEZE)
    ranking = pd.read_csv(R / "validation_ranking.csv")
    summary = pd.read_csv(R / "seed_summary.csv")
    latency = pd.read_csv(R / "latency.csv")
    comparison = ranking.merge(summary, on="profile").merge(latency, on="profile")
    comparison["checkpoint_mib"] = comparison.checkpoint_bytes / 2**20
    comparison.to_csv(R / "model_comparison.csv", index=False)
    compare_plot(comparison)
    per_seed = pd.read_csv(R / "validation_per_seed.csv").merge(
        pd.read_csv(R / "test_per_seed.csv"), on=["profile","architecture","seed","run_id"],
        validate="one_to_one")
    per_seed.to_csv(R / "per_seed.csv", index=False)
    protocol = pd.read_csv(R / "random_minus_grouped.csv").groupby("profile").mean(numeric_only=True)
    protocol = protocol.drop(columns=["seed"])
    info = dict(team=["Ahmed Hamdy 202302093", "Yasin Abdallah 202302084"],
                scope="PlantVillage potato only. Kaggle emmarex/plantdisease",
                counts=dict(zip(CLASSES, [1000,1000,152])), split=[1506,323,323], split_seed=42,
                design="Fixed group-aware v1. No verified physical leaf IDs. No field data.",
                training="AdamW, weighted cross-entropy from training labels, CUDA AMP. See configs.",
                selection=frozen["policy"], selection_sha256=digest(FREEZE),
                configs=frozen["configs"], validation_ranking=frozen["ranking"],
                results=comparison.to_dict("records"), champion=frozen["champion"],
                challenger=frozen["challenger"], variability="Sample SD over seeds 42, 123, 2026 on one split",
                paired_random_minus_grouped_validation=protocol.to_dict("index"),
                limitations="Different validation subjects and composition confound split contrasts. Only 23 healthy test images.")
    write(R / "methodology_results.json", info)
    print(comparison[["profile", "val_f1_mean", "macro_f1_mean", "macro_f1_std", "accuracy_mean",
                      "healthy_recall_mean", "median_ms"]].to_string(index=False))


if __name__ == "__main__":
    summarize()
