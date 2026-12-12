"""Descriptive top-label reliability on aligned validation probabilities."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold


def scaled(logits, temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    return softmax(np.asarray(logits, dtype=float)/temperature, axis=1)


def held_out(y, groups, splits=3):
    splitter = StratifiedGroupKFold(splits, shuffle=True, random_state=42)
    for fit, check in splitter.split(np.zeros(len(y)), y, groups):
        if set(np.asarray(groups)[fit]) & set(np.asarray(groups)[check]):
            raise ValueError("Shared group")
        yield fit, check


def aligned(rows, records):
    if (not rows.split.eq("validation").all() or rows.path.duplicated().any()
            or not np.array_equal(rows.path, records.path)
            or not np.array_equal(rows.target, records.target)):
        raise ValueError("Validation identity mismatch")
    p = records[["p0", "p1", "p2"]].to_numpy()
    if (not np.isfinite(p).all() or p.min() < 0 or p.max() > 1
            or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-8)
            or not np.array_equal(p.argmax(1), records.pred)):
        raise ValueError("Invalid probabilities or class order")
    return p


def reliability(y, p, bins, thresholds):
    y = np.asarray(y)
    conf = p.max(1)
    ok = p.argmax(1) == y
    frame = pd.DataFrame(dict(confidence=conf, accuracy=ok, count=1))
    grouped = frame.groupby(np.minimum((conf*bins).astype(int), bins-1))
    table = grouped.agg(dict(confidence="mean", accuracy="mean", count="sum"))
    table.index.name = "bin"
    error = (table.confidence-table.accuracy).abs()
    metrics = dict(ece=float((error*table["count"]).sum()/len(y)),
                   brier=float(np.square(p-np.eye(3)[y]).sum(1).mean()),
                   nll=float(-np.log(p[np.arange(len(y)), y].clip(1e-300)).mean()),
                   confidence=float(conf.mean()), accuracy=float(ok.mean()), errors=int((~ok).sum()))

    def risk(t):
        selected = conf >= t
        return dict(threshold=t, accepted=int(selected.sum()), coverage=float(selected.mean()),
                    risk=float((~ok[selected]).mean()) if selected.any() else None)
    curve = pd.DataFrame([risk(t) for t in np.unique(conf)[::-1]])
    return metrics, table.reset_index(), curve, [risk(t) for t in thresholds]
