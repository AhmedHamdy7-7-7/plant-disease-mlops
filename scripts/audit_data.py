"""Run once before splitting. Review candidate pairs before sealing the dataset."""

import json
import pandas as pd

from src.data import RAW, MANIFESTS, METRICS
from src.data.archive import extract
from src.data.audit import candidates, inspect_image, hash_sensitivity
from src.data.figures import image_grid, comparison
from src.data.geometry import local_matches
from src.data.split import VERSION


def audit() -> None:
    if VERSION.exists():
        raise FileExistsError("The split is sealed. Use saved audit evidence.")
    source = extract()
    print(source, flush=True)
    files = sorted(p for p in (RAW / "potato").rglob("*") if p.is_file())
    inventory = pd.DataFrame([inspect_image(p) for p in files])
    valid = inventory[inventory.error.eq("")]
    inventory.to_csv(MANIFESTS / "inventory.csv", index=False)
    inventory[inventory.error.ne("")].to_csv(METRICS / "corrupted.csv", index=False)
    dims = valid.groupby(["label", "width", "height", "mode", "channels", "format"])
    dims.size().reset_index(name="count").to_csv(METRICS / "dimensions.csv", index=False)
    image_grid(valid)
    hash_sensitivity(valid).to_csv(METRICS / "hash_sensitivity.csv", index=False)
    near = candidates(valid, cutoff=16)
    pairs = near[near.distance <= 8]
    print("counts", inventory.label.value_counts(), "pair distances", pairs.distance.value_counts())
    print("hash repeats", valid.sha256.duplicated().sum(), valid.pixel_sha256.duplicated().sum())
    pairs.to_csv(MANIFESTS / "candidates.csv", index=False, lineterminator="\n")
    display = pairs if len(pairs) else near.head(3)
    near[near.distance > 8].head(5).to_csv(METRICS / "borderline.csv", index=False)
    if (near.distance > 8).any():
        comparison(near[near.distance > 8].head(5), valid, "borderline.png")
    if len(display):
        comparison(display.head(4), valid, "duplicate_comparison.png")
    geometry = local_matches(valid)
    geometry.to_csv(METRICS / "geometry.csv", index=False, lineterminator="\n")
    supplement(valid, pairs, geometry)
    (METRICS / "source.json").write_text(json.dumps(source, indent=2))


def supplement(valid: pd.DataFrame, pairs: pd.DataFrame, geometry: pd.DataFrame) -> None:
    """Combine both queues, recording the evidence available for every edge."""
    import numpy as np
    from PIL import Image

    hashes = valid.set_index("path").phash.to_dict()
    combined = pairs.merge(geometry, on=["left", "right"], how="left")
    extra = geometry.merge(pairs, on=["left", "right"], how="left")
    combined = pd.concat([combined, extra[extra.distance.isna()]], ignore_index=True)
    combined["distance"] = [(int(hashes[a], 16) ^ int(hashes[b], 16)).bit_count()
                            for a, b in zip(combined.left, combined.right)]
    def pixels(path: str) -> np.ndarray:
        with Image.open(RAW / path) as im:
            return np.asarray(im.convert("RGB").resize((48, 48))).ravel()

    combined["rgb_correlation"] = [round(float(np.corrcoef(pixels(a), pixels(b))[0, 1]), 5)
                                   for a, b in zip(combined.left, combined.right)]
    combined.to_csv(MANIFESTS / "review_queue.csv", index=False, lineterminator="\n")
    for i in range(0, len(combined), 5):
        comparison(combined.iloc[i:i+5], valid, f"review_{i:03}.png")
    if len(combined) > len(pairs):
        comparison(combined.iloc[len(pairs):len(pairs)+3], valid, "rotated_views.png")


if __name__ == "__main__":
    audit()
