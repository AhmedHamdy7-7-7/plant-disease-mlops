"""Fixed validation inference. Transform the raw RGB before profile preprocessing."""
from io import BytesIO
from time import perf_counter

import mlflow
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from src.data import RAW
from src.data.loaders import preprocessing
from src.data.split import read_partition
from src.models import load_checkpoint
from src.utils.paths import ROOT
from .calibration import aligned, reliability, scaled
from .common import execute, folder, protocol, scores
from .plots import calibration_plot, examples, stress_plot


def perturb(im, kind, value, seed):
    linear = Image.Resampling.BILINEAR
    if kind == "clean":
        return im.copy()
    if kind in ("dark", "bright"):
        return ImageEnhance.Brightness(im).enhance(value)
    if kind == "contrast":
        return ImageEnhance.Contrast(im).enhance(value)
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(value))
    if kind == "noise":
        arr = np.asarray(im)
        noise = np.random.default_rng(seed).normal(size=arr.shape)
        return Image.fromarray(np.rint(arr+noise*value).clip(0, 255).astype("uint8"))
    if kind == "jpeg":
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=value, subsampling=2)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return decoded.convert("RGB")
    if kind == "rotation":
        return im.rotate(value, resample=linear, fillcolor=(128,)*3)
    if kind == "resolution":
        return im.resize((value, value), linear).resize(im.size, linear)
    raise ValueError(kind)


@torch.inference_mode()
def predict(model, images, transform, rows):
    logits = []
    for i in range(0, len(images), 16):
        batch = torch.stack([transform(img) for img in images[i:i+16]])
        logits.append(model(batch.cuda()).cpu().numpy())
    p = scaled(np.concatenate(logits), 1.)
    frame = rows[["path", "target"]].assign(pred=p.argmax(1), p0=p[:, 0], p1=p[:, 1], p2=p[:, 2])
    aligned(rows, frame)
    return frame


def stress(out, ref, rows, images, plan):
    model = load_checkpoint(ROOT / ref["checkpoint"], "cuda")
    transform = preprocessing(ref["profile"], False)
    settings = [("clean", 0, 0)] + [(key, level, v) for key, values in plan["levels"].items()
                                    for level, v in enumerate(values, 1)]
    indices = [int(rows.index[rows.target == i][0]) for i in range(3)]
    records, predictions, samples = [], [], []
    start = perf_counter()
    for step, (kind, level, v) in enumerate(settings):
        batch = [perturb(img, kind, v, plan["noise_seed"]+i) for i, img in enumerate(images)]
        result = predict(model, batch, transform, rows)
        conf = aligned(rows, result).max(1)
        stats = scores(rows.target, result.pred)
        if step == 0:
            clean, base, initial = result, stats, conf
            result.to_csv(out / "clean.csv", index=False)
        metrics = dict(**stats, confidence=float(conf.mean()),
                       confidence_change=float((conf-initial).mean()),
                       flip_rate=float((clean.pred != result.pred).mean()),
                       **{k+"_drop": base[k]-stats[k] for k in base})
        records.append(dict(kind=kind, level=level, value=v, **metrics))
        predictions.append(result.assign(kind=kind, level=level))
        if level in (0, 3):
            samples.append((kind, [(batch[i], result.pred.iloc[i], conf[i]) for i in indices]))
        mlflow.log_metrics(metrics, step=step)
        print(ref["profile"], kind, level, round(stats["macro_f1"], 4), flush=True)
    duration = perf_counter()-start
    df = pd.DataFrame(records)
    df.to_csv(out / "conditions.csv", index=False)
    pd.concat(predictions).to_csv(out / "predictions.csv.gz", index=False)
    examples(samples, ref["profile"], out / "examples.png")
    stress_plot(df, ref["profile"], out / "severity.png")
    mlflow.log_metric("duration_s", duration)
    return dict(duration_s=duration, conditions=records)


def evaluate(selection):
    rows = read_partition("validation")
    plan = protocol()
    images = []
    for path in rows.path:
        with Image.open(RAW / path) as im:
            images.append(ImageOps.exif_transpose(im).convert("RGB"))
    for role in ("champion", "challenger"):
        ref = next(r for r in selection["runs"] if r["run_id"] == selection[role])
        params = dict(reference_run_id=ref["run_id"], seed=ref["seed"], weights=ref["weights"],
                      parameters=ref["parameters"], architecture=ref["architecture"],
                      checkpoint_sha256=ref["checkpoint_sha256"], trainable=0, precision="float32",
                      batch=16, transforms=str(preprocessing(ref["profile"], False)))
        item = execute("robustness", role, dict(**params, variable="perturbation",
                       noise_seed=plan["noise_seed"], levels=plan["levels"]),
                       lambda out, rid: stress(out, ref, rows, images, plan))
        if role == "champion":
            source = folder("robustness", role) / item["run_id"]
            champion = params
    clean = pd.read_csv(source / "clean.csv", float_precision="round_trip")
    probs = aligned(rows, clean)

    def describe(out, rid):
        metrics, table, curve, cuts = reliability(rows.target, probs, plan["bins"], plan["thresholds"])
        table.to_csv(out / "bins.csv", index=False)
        curve.to_csv(out / "risk.csv", index=False)
        pd.DataFrame(cuts).to_csv(out / "abstention.csv", index=False)
        clean.assign(confidence=probs.max(1), correct=clean.pred == rows.target).to_csv(
            out / "confidence.csv", index=False)
        calibration_plot(table, curve, probs.max(1), clean.pred == rows.target, out / "reliability.png")
        mlflow.log_metrics(metrics)
        return dict(metrics=metrics, thresholds=cuts)

    execute("calibration", "champion", dict(**champion, variable="raw_softmax",
            source_run=source.name, bins=plan["bins"], thresholds=plan["thresholds"],
            method="Descriptive equal-width top-label ECE, summed Brier, natural NLL. No fitting."), describe)
