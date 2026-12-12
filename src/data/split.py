"""Deterministic class-stratified allocation of entire connected components."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import CLASSES, MANIFESTS
from .archive import digest

PARTS = ("train", "validation", "test")
VERSION = MANIFESTS / "v1"


def check_split(eligible: pd.DataFrame, assigned: pd.DataFrame) -> dict:
    """Check actual row identity as well as partition isolation, even under python -O."""
    if set(assigned.split) != set(PARTS):
        raise ValueError("Missing or unexpected partition")
    if assigned.path.duplicated().any() or eligible.path.duplicated().any():
        raise ValueError("Repeated image path")
    if set(assigned.path) != set(eligible.path):
        raise ValueError("Incomplete coverage")
    for key in ["sha256", "pixel_sha256", "group_id", "specimen_id"]:
        known = assigned[key].fillna("").ne("")
        if key != "specimen_id" and not known.all():
            raise ValueError(f"Missing {key}")
        if assigned[known].groupby(key).split.nunique().gt(1).any():
            raise ValueError(f"Overlap in {key}")
    for name, rows in assigned.groupby("split"):
        if set(rows.label) != set(CLASSES):
            raise ValueError(f"Missing class in {name}")
    cols = ["label", "target", "sha256", "pixel_sha256", "group_id", "specimen_id"]
    if not eligible.set_index("path")[cols].sort_index().equals(
            assigned.set_index("path")[cols].sort_index()):
        raise ValueError("Metadata differs from inventory")
    return {"unique_paths": True, "complete_coverage": True, "all_classes": True,
            "shared_sha256": 0, "shared_pixel_sha256": 0, "shared_groups": 0,
            "known_specimen_rows": int(assigned.specimen_id.fillna("").ne("").sum()),
            "shared_known_specimens": 0}


def allocate(eligible: pd.DataFrame, seed: int, fractions: dict) -> pd.DataFrame:
    """Place larger groups first, breaking size ties by a seeded permutation."""
    rng = np.random.default_rng(seed)
    ratios = np.array([fractions[key] for key in PARTS])
    if eligible.groupby("group_id").label.nunique().gt(1).any():
        raise ValueError("Quarantine conflicting components first")
    assignment = {}
    for label in CLASSES:
        rows = eligible[eligible.label == label]
        sizes = rows.groupby("group_id", sort=True).size()
        if len(sizes) < len(PARTS):
            raise ValueError(f"Too few groups for {label}")
        remaining = len(rows) * ratios
        counts = np.zeros(3, dtype=int)
        order = sorted(rng.permutation(sizes.index), key=lambda k: -sizes[k])
        for i, group in enumerate(order):
            empty = np.flatnonzero(counts == 0)
            if len(order) - i == len(empty):
                slot = empty[0]
            else:
                # Distribute large groups across partitions before filling with singletons.
                slot = int((remaining / ratios).argmax() if sizes[group] > 1 else remaining.argmax())
            assignment[group] = PARTS[slot]
            counts[slot] += sizes[group]
            remaining[slot] -= sizes[group]
    assigned = eligible.assign(split=eligible.group_id.map(assignment)).sort_values("path")
    check_split(eligible, assigned)
    return assigned


def seal(assigned: pd.DataFrame, settings: dict, folder: Path = VERSION) -> None:
    """Create a new read-only version. Never update an existing version in place."""
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in PARTS:
        path = folder / f"{name}.csv"
        assigned[assigned.split == name].to_csv(path, index=False, lineterminator="\n")
        hashes[name] = digest(path)
        path.chmod(0o444)
    record = folder / "lock.json"
    record.write_text(json.dumps({"settings": settings, "sha256": hashes}, indent=2))
    record.chmod(0o444)


def read_partition(name: str, folder: Path = VERSION, *, final_evaluation: bool = False) -> pd.DataFrame:
    if name not in PARTS or (name == "test" and not final_evaluation):
        raise ValueError("Unknown or locked partition")
    path = folder / f"{name}.csv"
    expected = json.loads((folder / "lock.json").read_text())["sha256"][name]
    if digest(path) != expected:
        raise ValueError("Partition checksum mismatch")
    rows = pd.read_csv(path, keep_default_na=False)
    if not rows.split.eq(name).all():
        raise ValueError("Partition label mismatch")
    return rows
