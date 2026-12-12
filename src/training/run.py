"""One independent run, with a separate stage and global validation tracker."""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import torch

from src.data import CLASSES, METRICS
from src.data.archive import digest
from src.data.loaders import class_weights, preprocessing
from src.data.split import VERSION
from src.mlops import (FREEZE, RESULTS, connect, environment, git_info, read, verified_lock, write)
from src.models import TARGET, build_model, counts, save_checkpoint, set_stage, weight_file
from src.utils.config import load_config
from src.utils.paths import CONFIGS, OUTPUTS, ROOT
from src.utils.runtime import seed_everything, select_device, use_amp
from .engine import Best, epoch
from .inputs import loaders, partitions


def curve(frame, name, path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for ax, measure in zip(axes, ["loss", "accuracy", "macro_f1"]):
        for part, color in zip(["train", "val"], ["#155C55", "#B55324"]):
            ax.plot(frame.epoch, frame[f"{part}_{measure}"], "o-", ms=4, color=color, label=part)
        if (frame.stage == "fine_tune").any():
            ax.axvline(frame[frame.stage == "fine_tune"].epoch.min() - .5, color="#708090", ls=":")
        ax.set(xlabel="Epoch", title=measure.replace("_", " ").title())
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18)
    axes[0].legend()
    fig.suptitle(name)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def stages(config):
    model = config["model"]
    if model["schedule"] == "scratch":
        return [("scratch", model["scratch"])]
    return [(name, config["training"][name]) for name in ("frozen", "fine_tune")]


def fit(profile, seed, batch, kind, run_id):
    cfg = load_config(profile)
    rt, hp = cfg["runtime"], cfg["training"]
    rt["batch_size"] = batch
    benchmark = kind == "benchmark"
    name = f"{profile}-{seed}"
    out = RESULTS / kind / name
    if benchmark:
        out = out / str(batch)
    out.mkdir(exist_ok=True, parents=True)
    checkpoint = OUTPUTS / "checkpoints" / f"{run_id}.pt"
    checkpoint.parent.mkdir(exist_ok=True, parents=True)
    seed_everything(seed)
    device = select_device(rt["device"])
    amp = use_amp(device, rt["amp"])
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    train, val = partitions(kind == "random")
    weights = class_weights(train)
    criterion = torch.nn.CrossEntropyLoss(weight=weights.to(device))
    train_dl, val_dl = loaders(profile, train, val, batch, seed, rt["num_workers"])
    overlap = len(set(train.group_id) & set(val.group_id))
    if kind != "random" and overlap:
        raise ValueError("Group overlap")
    split_hash = digest(VERSION / "lock.json")
    if kind == "random":
        assignment = pd.concat([train, val])[["path", "target", "split", "group_id"]]
        assignment.to_csv(out / "development.csv", index=False, lineterminator="\n")
        split_hash = digest(out / "development.csv")
    source = read(METRICS / "source.json")
    model = build_model(profile, pretrained=True).to(device, memory_format=torch.channels_last)
    info = dict(profile=profile, architecture=cfg["model"]["architecture"], seed=seed, kind=kind,
                batch=batch, weights=cfg["model"]["weights"] or "scratch", class_weights=weights.tolist(),
                pretrained_sha256=digest(weight_file(profile)) if profile != "baseline" else "none",
                mapping=dict(zip(CLASSES, range(3))), dataset=source["source"],
                version=source["archive_sha256"], manifest_sha256=split_hash, split_seed=42,
                protocol="stratified_random" if kind == "random" else "stratified_group",
                shared_groups=overlap, device=str(device), amp=amp, target_layer=TARGET[profile],
                parameters=counts(model)["parameters"], transforms=str(preprocessing(profile, True)),
                optimizer=hp["optimizer"], loss=hp["loss"], patience=hp["patience"],
                weight_decay=hp["weight_decay"], image_size=cfg["data"]["image_size"], **git_info())
    for stage, spec in stages(cfg):
        set_stage(model, profile, stage)
        info.update({f"{stage}_trainable": counts(model)["trainable"], f"{stage}_lr": spec["lr"],
                     f"{stage}_epochs": 1 if benchmark else spec["epochs"]})
    mlflow.log_params(info)
    mlflow.log_dict(environment(), "environment.json")
    mlflow.log_dict(cfg, "config.json")
    mlflow.log_artifacts(str(CONFIGS), "configs")
    mlflow.log_artifact(str(VERSION / "lock.json"))
    if kind == "random":
        mlflow.log_artifact(str(out / "development.csv"))
    write(out / "config.json", cfg)
    best = Best()
    history = []
    start = time.perf_counter()
    for stage, spec in stages(cfg):
        if stage == "fine_tune":
            model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state"])
        set_stage(model, profile, stage)
        stage_best = Best()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=spec["lr"], weight_decay=hp["weight_decay"])
        scaler = torch.amp.GradScaler(device.type, enabled=amp)
        for _ in range(1 if benchmark else spec["epochs"]):
            step = len(history) + 1
            tick = time.perf_counter()
            tr, _ = epoch(model, train_dl, criterion, device, amp, profile=profile, stage=stage,
                          optimizer=optimizer, scaler=scaler, limit=10 if benchmark else None)
            va, report = epoch(model, val_dl, criterion, device, amp, limit=6 if benchmark else None)
            values = {**{"train_" + k: v for k,v in tr.items()}, **{"val_" + k: v for k,v in va.items()},
                      "lr": spec["lr"], "epoch": step, "seconds": time.perf_counter() - tick,
                      "peak_mib": torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else 0}
            if benchmark:
                values["estimated_epoch_s"] = tr["batch_s"]*len(train_dl) + va["batch_s"]*len(val_dl)
            stage_best.update(va["macro_f1"])
            if best.update(va["macro_f1"]):
                best_epoch, best_accuracy, best_stage = step, va["accuracy"], stage
                save_checkpoint(checkpoint, model, profile, seed=seed, run_id=run_id, epoch=step,
                                val_macro_f1=best.score, stage=stage)
                write(out / "validation_report.json", report)
            history.append(dict(stage=stage, **values))
            pd.DataFrame(history).to_csv(out / "history.csv", index=False)
            mlflow.log_metrics(values, step=step)
            print(name, stage, step, f"F1 {va['macro_f1']:.4f} acc {va['accuracy']:.4f}",
                  f"{values['seconds']:.1f}s GPU {values['peak_mib']:.0f} MiB", flush=True)
            if stage_best.stale >= hp["patience"]:
                break
    duration = time.perf_counter() - start
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state"])
    model.eval()
    curve(pd.DataFrame(history), f"{kind} · {name}", out / "curves.png")
    metrics = dict(best_val_macro_f1=best.score, best_val_accuracy=best_accuracy,
                   best_epoch=best_epoch, duration_s=duration, peak_allocated_mib=history[-1]["peak_mib"])
    result = dict(**info, **metrics, run_id=run_id, best_stage=best_stage, epochs=len(history),
                  config_sha256=digest(out / "config.json"), checkpoint=checkpoint.relative_to(ROOT).as_posix(),
                  checkpoint_sha256=digest(checkpoint), checkpoint_bytes=checkpoint.stat().st_size)
    mlflow.log_metrics(metrics)
    mlflow.log_artifact(str(checkpoint), "checkpoint")
    mlflow.log_artifacts(str(out), "training")
    mlflow.log_dict(result, "summary.json")
    return out, result


def run(profile, seed, batch, kind):
    if FREEZE.exists():
        raise RuntimeError("Selection frozen. Fitting disabled.")
    verified_lock()
    connect(kind)
    with mlflow.start_run(run_name=f"{kind}-{profile}-{seed}-b{batch}") as active:
        try:
            out, result = fit(profile, seed, batch, kind, active.info.run_id)
        except BaseException as exc:
            mlflow.set_tag("failure", str(exc)[:400])
            raise
    write(out / "summary.json", result)
    return result
