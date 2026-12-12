"""Rebuild descriptive tables from completed runs without model execution."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.data.split import read_partition
from src.mlops import RESULTS, read, write
from . import LABEL, OUT
from .ablation import ARMS
from .common import scores, protocol
from .plots import COLORS, save, SHORT

FIG = OUT / "figures"
COMPARISONS = {"A": ("imagenet", "random"), "B": ("staged", "unweighted"),
               "C": ("staged", "noaug"), "D": ("staged", "head")}
TITLES = dict(imagenet="Full · ImageNet", random="Full · random", staged="Staged reference",
              unweighted="Unweighted", noaug="No augmentation", head="Head only")
MEASURES = list(scores(np.arange(3), np.arange(3)))


def export(frame, name):
    frame.to_csv(OUT / f"{name}.csv", index=False)
    return json.loads(frame.to_json(orient="records", double_precision=15))


def training(rows):
    results, curves, matrices = [], [], []
    for seed in protocol()["seeds"]:
        arms = [k for k in ARMS if (OUT / "ablations" / f"{k}-{seed}/summary.json").exists()]
        if not arms:
            continue
        for arm in [*arms, "staged"]:
            context = arm == "staged"
            base = RESULTS/"primary"/f"efficientnetv2-{seed}" if context else OUT/"ablations"/f"{arm}-{seed}"
            item = read(base / "summary.json")
            path = base if context else base/item["run_id"]
            if context:
                # Perfect validation scores uniquely identify every cell of this matrix.
                if item["best_val_accuracy"] != 1 or item["best_val_macro_f1"] != 1:
                    raise ValueError("Need validation predictions for nonperfect reference")
                pred = rows.target
            else:
                val = pd.read_csv(path / "validation.csv")
                if not val[["path", "target"]].equals(rows[["path", "target"]]):
                    raise ValueError("Validation order")
                pred = val.pred
            metrics = scores(rows.target, pred)
            h = pd.read_csv(path / "history.csv")
            best = h.loc[h.val_macro_f1.idxmax()]
            if best.epoch != item["best_epoch"] or not np.isclose(metrics["macro_f1"], best.val_macro_f1):
                raise ValueError("Inconsistent summary")
            curves.append(h.assign(seed=seed, arm=arm))
            cm = confusion_matrix(rows.target, pred, labels=range(3))
            for actual, line in zip(SHORT, cm):
                matrices.append(dict(seed=seed, arm=arm, actual=actual, **dict(zip(SHORT, line))))
            results.append(dict(scope=LABEL, arm=arm, seed=seed, reused=context, run_id=item["run_id"],
                                **metrics, best_epoch=item["best_epoch"], epochs=item["epochs"],
                                duration_s=item["duration_s"], train_loss=best.train_loss,
                                val_loss=best.val_loss, train_macro_f1=best.train_macro_f1,
                                gap_pp=100*(best.train_macro_f1-best.val_macro_f1),
                                first_f1=h.val_macro_f1.iloc[0], final_f1=h.val_macro_f1.iloc[-1],
                                first_trainable=item.get("full_trainable", item.get("frozen_trainable")),
                                last_trainable=item.get("full_trainable", item.get("fine_tune_trainable",
                                                                                    item.get("head_trainable")))))
    return pd.DataFrame(results), pd.concat(curves), pd.DataFrame(matrices)


def aggregate(df, key):
    items = []
    for name, block in df.groupby(key, sort=False):
        cols = block.select_dtypes("number").drop(columns="seed")
        stats = {k+"_mean": v for k, v in cols.mean().items()}
        if len(block) > 1:
            stats.update({k+"_sd": v for k, v in cols.std(ddof=1).items()})
        items.append({key: name, "n": len(block), **stats})
    return pd.DataFrame(items)


def differences(df):
    paired = []
    for seed, block in df.groupby("seed"):
        lookup = block.set_index("arm")
        for key, (left, right) in COMPARISONS.items():
            if left in lookup.index and right in lookup.index:
                paired.append(dict(comparison=key, seed=seed, left=left, right=right,
                                   **{k+"_pp": 100*(lookup.loc[left, k]-lookup.loc[right, k])
                                      for k in MEASURES}))
    return pd.DataFrame(paired)


def train_figures(df, hist, matrices):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, (key, pair) in zip(axes.flat, COMPARISONS.items()):
        for color, arm in zip(COLORS, pair):
            subset = hist[hist.arm == arm]
            for i, (_, series) in enumerate(subset.groupby("seed")):
                ax.plot(series.epoch, series.val_macro_f1*100, "o-", ms=3, color=color,
                        alpha=.8, label=TITLES[arm] if not i else None)
        ax.set(title=key+"   "+dict(A="Initialization", B="Loss weighting", C="Augmentation",
                                     D="Fine-tuning")[key], xlabel="Epoch", ylabel="Validation macro-F1 (%)")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc="lower right")
    save(fig, FIG/"convergence.png", "Learning trajectories  |  One line per training seed")
    seeds = df.seed.unique()
    fig, axes = plt.subplots(len(seeds), 2, figsize=(7, 3*len(seeds)), layout="constrained", squeeze=False)
    for axes_row, seed in zip(axes, seeds):
        for arm, ax in zip(["staged", "unweighted"], axes_row):
            sub = matrices[(matrices.seed == seed) & (matrices.arm == arm)]
            if sub.empty:
                ax.axis("off")
                continue
            cm = sub[SHORT].to_numpy()
            ax.imshow(cm, cmap="GnBu", vmin=0, vmax=150)
            for (i, j), n in np.ndenumerate(cm):
                ax.text(j, i, str(n), ha="center", va="center", color="white" if n>85 else "#14233e")
            ax.set_xticks(range(3), ["Early", "Late", "Healthy"])
            ax.set_yticks(range(3), ["Early", "Late", "Healthy"])
            ax.set(title=f"{TITLES[arm]} · {seed}", xlabel="Predicted", ylabel="Actual")
    save(fig, FIG/"weighting.png", "Class weighting  |  Counts per seed")


def robustness():
    frames = []
    for role in ("champion", "challenger"):
        path = OUT/"robustness"/role/"summary.json"
        if path.exists():
            item = read(path)
            frames.append(pd.DataFrame(item["conditions"]).assign(role=role, run_id=item["run_id"]))
    if not frames:
        return []
    data = pd.concat(frames)
    kinds = list(protocol()["levels"])
    fig, axes = plt.subplots(1, len(frames), figsize=(5*len(frames), 5), layout="constrained", squeeze=False)
    fig2, ax2 = plt.subplots(figsize=(10, 4.5), layout="constrained")
    for i, (ax, model) in enumerate(zip(axes.flat, frames)):
        label = ["EfficientNetV2-B0", "MobileNetV2"][i]
        matrix = model.iloc[1:].macro_f1_drop.to_numpy().reshape(8, 3)*100
        im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=max(1, data.macro_f1_drop.max()*100))
        for (r, c), v in np.ndenumerate(matrix):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center",
                    color="white" if v > im.norm.vmax*.62 else "#162637")
        ax.set_xticks(range(3), ["Mild", "Moderate", "Severe"])
        ax.set_yticks(range(8), [k.title() for k in kinds])
        ax.set_title(label)
        severe = model[model.level.isin([0, 3])]
        ax2.bar(np.arange(9)+(i-.5)*.36, severe.macro_f1*100, width=.36, label=label, color=COLORS[i])
    save(fig, FIG/"heatmap.png", "Macro-F1 drop from clean validation (percentage points)")
    ax2.set_xticks(range(9), ["Clean"]+[k.title() for k in kinds], rotation=25)
    ax2.set_ylabel("Macro-F1 (%)")
    ax2.legend(ncol=2, loc="lower left")
    save(fig2, FIG/"severe.png", "Clean and severe perturbations")
    return export(data, "robustness")


def main():
    FIG.mkdir(exist_ok=True)
    df, hist, matrices = training(read_partition("validation"))
    paired = differences(df)
    stages = hist[hist.arm == "staged"].groupby(["seed", "stage"]).val_macro_f1.max().unstack()
    stages["change_pp"] = (stages.fine_tune-stages.frozen)*100
    data = dict(scope=LABEL, per_seed=export(df, "summary"), aggregate=export(aggregate(df, "arm"), "aggregate"),
                confusion=export(matrices, "confusion"), stage_maxima=export(stages.reset_index(), "stages"),
                robustness=robustness())
    export(hist, "history")
    train_figures(df, hist, matrices)
    if len(paired):
        data.update(paired=export(paired, "paired"), contrasts=export(aggregate(paired, "comparison"), "contrasts"))
    cal = OUT/"calibration/champion/summary.json"
    if cal.exists():
        data["calibration"] = read(cal)
    write(OUT/"summary.json", data)


if __name__ == "__main__":
    main()
