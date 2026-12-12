"""Publication figures use proportions internally and label display units."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import LABEL

SHORT = ["Early blight", "Late blight", "Healthy"]
MODELS = {"efficientnetv2": "EfficientNetV2-B0", "mobilenetv2": "MobileNetV2"}
COLORS = ["#12665e", "#b24c22", "#425aa0"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "font.size": 10, "axes.labelcolor": "#243949", "text.color": "#132839"})


def save(fig, path, title, dpi=230):
    fig.suptitle(title+"\n"+LABEL, fontsize=13)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def examples(samples, model, path):
    fig, axes = plt.subplots(9, 3, figsize=(7.6, 20), layout="constrained")
    for row, (kind, items) in enumerate(samples):
        for col, (image, pred, conf) in enumerate(items):
            ax = axes[row, col]
            ax.imshow(image)
            ax.set(xticks=[], yticks=[])
            if not col:
                ax.set_ylabel(kind.title(), weight="bold")
            if not row:
                ax.set_title("True "+SHORT[col].lower())
            ax.set_xlabel(f"{SHORT[pred]}  {conf:.1%}", color=COLORS[int(pred != col)])
    save(fig, path, MODELS[model]+"  |  Clean and severe conditions · prediction and confidence", 145)


def stress_plot(df, model, path):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained", sharey=True)
    for ax, (name, sub) in zip(axes.flat, df.iloc[1:].groupby("kind", sort=False)):
        for color, key, label in zip(COLORS, ["macro_f1", "balanced_accuracy", "healthy_recall"],
                                     ["Macro-F1", "Balanced accuracy", "Healthy recall"]):
            ax.plot(range(4), np.r_[df[key].iloc[0], sub[key]]*100, "o-", ms=4, label=label, color=color)
        ax.set_title(name.title())
        ax.set_xticks(range(4), ["Clean", "Mild", "Mod.", "Severe"], fontsize=8)
        ax.set_ylim(-2, 104)
        ax.grid(axis="y", alpha=.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Score (%)")
    axes[0, 0].legend(fontsize=8, loc="lower left")
    save(fig, path, MODELS[model]+"  |  Sensitivity by severity")


def calibration_plot(bins, curve, conf, ok, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    ax, rel, risk = axes
    for mask, color, key in [(ok, COLORS[0], "Correct"), (~ok, COLORS[1], "Incorrect")]:
        ax.hist(conf[mask], bins=np.linspace(min(.9, conf.min()), 1, 21),
                color=color, label=f"{key} · {mask.sum()}", alpha=.85)
    ax.set(title="Confidence by outcome", xlabel="Maximum probability", ylabel="Images")
    ax.legend(loc="upper left", fontsize=9)
    rel.plot([0, 1], [0, 1], ":", color="#657486")
    rel.scatter(bins.confidence, bins.accuracy, s=32+bins["count"]*.45, color=COLORS[0])
    rel.set(title="Occupied reliability bins", xlabel="Mean confidence", ylabel="Accuracy",
            xlim=(0, 1.05), ylim=(0, 1.05))
    risk.step(curve.coverage*100, curve.risk*100, where="post", color=COLORS[1])
    risk.set(title="Selective risk", xlabel="Coverage (%)", ylabel="Errors among accepted (%)",
             ylim=(-.5, max(2, curve.risk.max()*105)))
    for axis in axes:
        axis.grid(alpha=.15)
    save(fig, path, "EfficientNetV2-B0  |  Unadjusted probabilities")
