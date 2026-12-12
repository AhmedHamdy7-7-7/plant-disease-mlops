"""Apply documented candidate decisions and seal the primary partitions once."""

import json
import pandas as pd

from src.data import CLASSES, MANIFESTS, METRICS, RAW
from src.data.archive import digest
from src.data.audit import group_images
from src.data.figures import distribution
from src.data.split import PARTS, VERSION, allocate, check_split, seal
from src.utils.config import load_config
from src.utils.paths import ROOT


def prepare() -> None:
    if VERSION.exists():
        raise FileExistsError("Existing sealed split")
    inventory = pd.read_csv(MANIFESTS / "inventory.csv", keep_default_na=False, dtype={"phash": str})
    valid = inventory[inventory.error.eq("")]
    for row in valid.itertuples():
        if digest(RAW / row.path) != row.sha256:
            raise ValueError(f"Raw image changed: {row.path}")

    queue = MANIFESTS / "review_queue.csv"
    pairs = pd.read_csv(queue)
    review = json.loads((ROOT / "configs" / "review.json").read_text())
    if review["queue_sha256"] != digest(queue):
        raise ValueError("Review does not match candidate queue")
    links = set(review["link"])
    rejected = set(review["no_link"])
    if links & rejected or links | rejected != set(pairs.index):
        raise ValueError("Review each candidate")
    pairs["link"] = pairs.index.isin(links)
    pairs.to_csv(METRICS / "similarity.csv", index=False)
    confirmed = list(zip(pairs.loc[pairs.link, "left"], pairs.loc[pairs.link, "right"]))
    frame = group_images(inventory, confirmed)
    frame.to_csv(MANIFESTS / "images.csv", index=False)
    groups = frame[frame.group_size.gt(1)].sort_values(["group_id", "path"])
    groups.to_csv(MANIFESTS / "duplicate_groups.csv", index=False)
    eligible = frame[frame.eligible]
    counts = pd.DataFrame({name: table.label.value_counts() for name, table in
                           [("raw", inventory), ("valid", valid), ("eligible", eligible)]}).loc[list(CLASSES)]
    counts["share"] = counts.valid / len(valid)
    counts.to_csv(METRICS / "class_distribution.csv", index_label="label")
    distribution(counts[["valid"]], "class_distribution.png", "Valid potato images by class")
    settings = load_config()["split"]
    assigned = allocate(eligible, settings["seed"], settings["fractions"])
    repeated = allocate(eligible, settings["seed"], settings["fractions"])
    pd.testing.assert_frame_equal(assigned, repeated)
    checks = check_split(eligible, assigned)
    table = pd.crosstab(assigned.label, assigned.split).loc[list(CLASSES), list(PARTS)]
    table.to_csv(METRICS / "split_distribution.csv")
    components = assigned.drop_duplicates("group_id")
    pd.crosstab(components.group_size, components.split).loc[:, list(PARTS)].to_csv(
        METRICS / "group_distribution.csv")
    distribution(table, "split_distribution.png", "Group-aware split   /   Seed 42")
    summary = {
        "raw": len(frame), "valid": len(valid), "corrupt": len(frame)-len(valid),
        "eligible": len(eligible), "classes": counts.valid.to_dict(),
        "imbalance_ratio": float(counts.valid.max()/counts.valid.min()),
        "excess_byte_copies": int(valid.sha256.duplicated().sum()),
        "excess_pixel_copies": int(valid.pixel_sha256.duplicated().sum()),
        "phash_candidates": int(pairs.distance.le(8).sum()),
        "geometry_candidates": int(pairs.inliers.notna().sum()),
        "unique_candidates": len(pairs), "linked_pairs": len(confirmed),
        "non_singleton_groups": int(groups.group_id.nunique()), "grouped_rows": len(groups),
        "conflicting_groups": int(frame[frame.conflict].group_id.nunique()),
        "excluded_conflict_rows": int(frame.conflict.sum()),
        "split_counts": table.sum().to_dict(), "fractions": (table.sum()/len(assigned)).to_dict(),
        "checks": {**checks, "seed_reproduced": True},
    }
    report = json.dumps(summary, indent=2)
    print(report, table, sep="\n")
    (METRICS / "audit.json").write_text(report)
    seal(assigned, {**settings, "inventory_sha256": digest(MANIFESTS / "images.csv"),
                    "review_sha256": digest(ROOT / "configs" / "review.json")})


if __name__ == "__main__":
    prepare()
