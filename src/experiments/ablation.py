"""Training interventions on the fixed development partitions."""
import time

import mlflow
import numpy as np
import pandas as pd
import torch

from src.data.archive import digest
from src.data.loaders import class_weights, preprocessing
from src.data.split import VERSION
from src.mlops import write
from src.models import build_model, counts, save_checkpoint, set_stage, weight_file
from src.training.engine import Best, epoch
from src.training.inputs import loaders, partitions
from src.training.run import curve
from src.utils.config import load_config
from src.utils.runtime import seed_everything
from .common import execute, protocol, scores

PROFILE = "efficientnetv2"
ARMS = ("imagenet", "random", "unweighted", "noaug", "head")


def intervention(arm):
    if arm not in (*ARMS, "staged"):
        raise ValueError(arm)
    return dict(pretrained=arm != "random", weighted=arm != "unweighted",
                augmentation=arm != "noaug", schedule="full" if arm in ARMS[:2]
                else "head" if arm == "head" else "partial")


def reference(selection, seed):
    row = next(r for r in selection["runs"] if r["profile"] == PROFILE and r["seed"] == seed)
    if (selection["configs"][PROFILE] != load_config(PROFILE) or row["kind"] != "primary"
            or row["manifest_sha256"] != digest(VERSION / "lock.json")
            or row["batch"] != 16 or row["shared_groups"] or not row["amp"]
            or row["transforms"] != str(preprocessing(PROFILE, True))
            or row["pretrained_sha256"] != digest(weight_file(PROFILE))
            or row["class_weights"] != class_weights(partitions()[0]).tolist()):
        raise ValueError("Incompatible staged reference")
    return row


def train(seed, selection, arms=ARMS):
    cfg = load_config(PROFILE)
    hp = cfg["training"]
    plan = protocol()
    if seed not in plan["seeds"]:
        raise ValueError(seed)
    ref = reference(selection, seed)
    train_rows, val = partitions()
    if set(train_rows.group_id) & set(val.group_id):
        raise ValueError("Overlapping groups")
    device = torch.device("cuda")
    for arm in arms:
        flags = intervention(arm)
        full = flags["schedule"] == "full"
        phases = [("full", plan["end_to_end"])] if full else [
            ("frozen", hp["frozen"]), ("head" if arm == "head" else "fine_tune", hp["fine_tune"])]
        weights = class_weights(train_rows) if flags["weighted"] else torch.ones(3)
        params = dict(**flags, seed=seed, architecture=ref["architecture"], variable=arm,
                      reference_run_id=matched if arm == "random" else ref["run_id"],
                      weights=ref["weights"] if flags["pretrained"] else "random",
                      class_weights=weights.tolist(), batch=16, amp=True, optimizer="AdamW",
                      weight_decay=hp["weight_decay"], patience=0 if full else hp["patience"],
                      phases=dict(phases), image_size=224,
                      transforms=str(preprocessing(PROFILE, flags["augmentation"])))

        def fit(out, rid):
            seed_everything(seed)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            tr, va = loaders(PROFILE, train_rows, val, 16, seed, 0)
            if not flags["augmentation"]:
                tr.dataset.transform = preprocessing(PROFILE, False)
            criterion = torch.nn.CrossEntropyLoss(weight=weights.to(device))
            model = build_model(PROFILE, flags["pretrained"]).to(device, memory_format=torch.channels_last)
            best = Best()
            checkpoint = out / "best.pt"
            history, sizes = [], {}
            start = time.perf_counter()
            for index, (stage, spec) in enumerate(phases):
                if index:
                    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state"])
                # The engine's generic all-layer switch enables gradients and train mode
                # on every module. Model creation and checkpoint metadata stay EfficientNet.
                mode = ("baseline", "scratch") if full else (PROFILE, "frozen" if stage == "head" else stage)
                set_stage(model, *mode)
                sizes[stage+"_trainable"] = counts(model)["trainable"]
                optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                              lr=spec["lr"], weight_decay=hp["weight_decay"])
                scaler = torch.amp.GradScaler("cuda")
                local = Best()
                for _ in range(spec["epochs"]):
                    step = len(history)+1
                    tick = time.perf_counter()
                    a, _ = epoch(model, tr, criterion, device, True, profile=mode[0], stage=mode[1],
                                 optimizer=optimizer, scaler=scaler)
                    preds = []
                    hook = model.register_forward_hook(lambda m, x, z: preds.append(z.detach().argmax(1)))
                    b, report = epoch(model, va, criterion, device, True)
                    hook.remove()
                    pred = torch.cat(preds).cpu().numpy()
                    metrics = scores(val.target, pred)
                    if not np.isclose(metrics["macro_f1"], b["macro_f1"]):
                        raise ValueError("Validation order")
                    values = dict(epoch=step, lr=spec["lr"], seconds=time.perf_counter()-tick,
                                  **{"train_"+k: v for k, v in a.items()},
                                  **{"val_"+k: v for k, v in {**b, **metrics}.items()})
                    history.append(dict(stage=stage, **values))
                    local.update(b["macro_f1"])
                    if best.update(b["macro_f1"]):
                        winner = dict(best_epoch=step, best_stage=stage, **metrics)
                        save_checkpoint(checkpoint, model, PROFILE, seed=seed, run_id=rid, epoch=step)
                        write(out / "validation_report.json", report)
                        val[["path", "target"]].assign(pred=pred).to_csv(out / "validation.csv", index=False)
                    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
                    mlflow.log_metrics(values, step=step)
                    print(arm, seed, step, round(b["macro_f1"], 4), round(values["seconds"], 1), flush=True)
                    if not full and local.stale >= hp["patience"]:
                        break
            elapsed = time.perf_counter()-start
            curve(pd.DataFrame(history), f"Exploratory validation · {arm} · {seed}", out / "curves.png")
            sizes["parameters"] = counts(model)["parameters"]
            mlflow.log_params(sizes)
            result = dict(**winner, duration_s=elapsed, epochs=len(history),
                          peak_mib=torch.cuda.max_memory_allocated()/2**20)
            mlflow.log_metrics({k: v for k, v in result.items() if k != "best_stage"})
            return dict(**result, **sizes)

        item = execute("ablations", f"{arm}-{seed}", params, fit)
        if arm == "imagenet":
            matched = item["run_id"]
