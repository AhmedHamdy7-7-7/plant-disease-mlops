"""Weighted classification steps. Metrics are accumulated across whole epochs."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.data import CLASSES
from src.models import set_stage


@dataclass
class Best:
    score: float = -1
    stale: int = 0

    def update(self, value: float) -> bool:
        if not np.isfinite(value):
            raise ValueError("Invalid validation metric")
        if value > self.score:
            self.score, self.stale = value, 0
            return True
        self.stale += 1
        return False


def metrics(y, pred) -> dict:
    return dict(accuracy=float(accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)))


def epoch(model, loader, criterion, device, amp, *, profile=None, stage=None,
          optimizer=None, scaler=None, limit=None):
    training = optimizer is not None
    if training:
        set_stage(model, profile, stage)
    else:
        model.eval()
    truth, predictions, losses, mass = [], [], [], []
    times = []
    start = perf_counter()
    if training and limit:
        before = model.classifier[-1].weight if profile != "efficientnetv2" else model.classifier.weight
        initial = before.detach().clone()
    for step, (x, y) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=amp):
            logits = model(x)
            if logits.shape != (len(y), 3):
                raise ValueError("Expected three logits")
            loss = criterion(logits, y)
        if training:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        truth.append(y)
        predictions.append(logits.detach().argmax(1))
        mass.append(criterion.weight[y].sum())
        losses.append(loss.detach() * mass[-1])
        if limit:
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(perf_counter() - start)
            start = perf_counter()
            if step >= limit:
                break
    actual = torch.cat(truth).cpu().numpy()
    pred = torch.cat(predictions).cpu().numpy()
    result = metrics(actual, pred)
    result["loss"] = float(torch.stack(losses).sum() / torch.stack(mass).sum())
    if not np.isfinite(result["loss"]):
        raise FloatingPointError("Non-finite loss")
    if limit:
        result["batch_s"] = float(np.mean(times[2:]))
        if training:
            delta = float((initial - before.detach()).abs().max())
            if not np.isfinite(delta) or delta <= 0:
                raise RuntimeError("No finite update")
            result["max_head_change"] = delta
    report = classification_report(actual, pred, labels=[0, 1, 2], target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    return result, report
