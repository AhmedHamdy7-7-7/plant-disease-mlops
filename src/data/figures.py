"""Pre-split evidence panels and aggregate class counts."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageOps

from . import CLASSES, FIGURES, RAW

NAMES = ("Early blight", "Late blight", "Healthy")
COLORS = ["#14665E", "#D78438", "#43669C"]


def _save(fig, name: str) -> None:
    fig.savefig(FIGURES / name, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def distribution(counts: pd.DataFrame, name: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    counts = counts.loc[list(CLASSES)].copy()
    counts.index = NAMES
    counts.plot.bar(ax=ax, color=COLORS, rot=0, width=.7, legend=len(counts.columns) > 1)
    for bars in ax.containers:
        ax.bar_label(bars, padding=3, fontsize=9)
    ax.set(title=title, xlabel="", ylabel="Images", ylim=(0, counts.max().max()*1.22))
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.16)
    _save(fig, name)


def _show(ax, path: str) -> None:
    with Image.open(RAW / path) as im:
        ax.imshow(ImageOps.exif_transpose(im).convert("RGB"))
    ax.axis("off")


def image_grid(valid: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 5, figsize=(10, 6), layout="constrained")
    for label, name, row in zip(CLASSES, NAMES, axes):
        subset = valid[valid.label == label].sample(5, random_state=42)
        for ax, path in zip(row, subset.path):
            _show(ax, path)
        row[0].set_title(name, loc="left", weight="bold")
    fig.suptitle("Potato leaves   /   Seeded sample before partitioning", fontsize=14)
    _save(fig, "class_grid.png")


def comparison(pairs: pd.DataFrame, valid: pd.DataFrame, filename: str) -> None:
    labels = valid.set_index("path").label.map(dict(zip(CLASSES, NAMES)))
    fig, axes = plt.subplots(len(pairs), 2, figsize=(5, len(pairs)*2.45),
                             squeeze=False, layout="constrained")
    for row, pair in zip(axes, pairs.itertuples()):
        for ax, path in zip(row, (pair.left, pair.right)):
            _show(ax, path)
        row[0].set_title(f"#{pair.Index}   {labels[pair.left]}", fontsize=10)
        row[1].set_title(f"{labels[pair.right]}   ·   d = {pair.distance}", fontsize=10)
    _save(fig, filename)
