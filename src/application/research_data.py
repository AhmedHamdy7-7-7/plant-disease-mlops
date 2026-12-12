"""Readers for published aggregates. No evaluation or access to test images."""
import json
from pathlib import Path

import pandas as pd

from src.utils.paths import OUTPUTS


def table(relative, columns, root=OUTPUTS):
    df = pd.read_csv(Path(root)/relative)
    if df.empty or not set(columns) <= set(df.columns) or df[list(columns)].isna().any().any():
        raise ValueError("Incomplete table")
    return df


def document(relative, root=OUTPUTS):
    with (Path(root)/relative).open(encoding="utf8") as f:
        return json.load(f)


def robustness(root=OUTPUTS):
    df = table("supplementary/robustness.csv",
               ["role", "kind", "level", "macro_f1", "balanced_accuracy",
                "early_recall", "late_recall", "healthy_recall", "flip_rate"], root)
    expected = {(role, kind, level) for role in ("champion", "challenger")
                for kind in ("clean", "blur", "bright", "dark", "contrast",
                             "resolution", "rotation", "jpeg", "noise")
                for level in ([0] if kind == "clean" else [1, 2, 3])}
    if len(df) != len(expected) or set(zip(df.role, df.kind, df.level)) != expected:
        raise ValueError("Incomplete condition coverage")
    return df
