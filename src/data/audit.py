"""Inventory, similarity candidates and reviewed connected components."""

from hashlib import sha256
from itertools import combinations
from io import BytesIO
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image, ImageOps

from . import CLASSES, RAW
from .archive import digest


def inspect_image(path: Path, base: Path = RAW) -> dict:
    """Verify the header and force decoding. Pixel hashes include RGB dimensions."""
    row = dict(path=path.relative_to(base).as_posix(), label=path.parent.name,
               target=CLASSES.index(path.parent.name), specimen_id="", error="")
    try:
        row.update(bytes=path.stat().st_size, sha256=digest(path))
        with Image.open(path) as im:
            row.update(width=im.width, height=im.height, mode=im.mode,
                       channels=len(im.getbands()), format=im.format)
            im.verify()
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            row["pixel_sha256"] = sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            row["phash"] = str(imagehash.phash(rgb, hash_size=8))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def candidates(valid: pd.DataFrame, cutoff: int = 8) -> pd.DataFrame:
    """Exhaustively compare all 64-bit pHashes. This is a review queue only."""
    hashes = [(p, int(h, 16)) for p, h in zip(valid.path, valid.phash)]
    pairs = []
    for (a, x), (b, y) in combinations(hashes, 2):
        distance = (x ^ y).bit_count()
        if distance <= cutoff:
            pairs.append((a, b, distance))
    return pd.DataFrame(pairs, columns=["left", "right", "distance"]).sort_values(
        ["distance", "left", "right"], ignore_index=True)


def hash_sensitivity(valid: pd.DataFrame) -> pd.DataFrame:
    """Probe hash invariance in memory. No transformed sample enters the inventory."""
    rows = []
    for row in valid.groupby("label").sample(n=20, random_state=42).itertuples():
        with Image.open(RAW / row.path) as image, BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=85)
            buffer.seek(0)
            original = imagehash.hex_to_hash(row.phash)
            with Image.open(buffer) as compressed:
                rotated = image.transpose(Image.Transpose.ROTATE_90)
                rows.append((row.path, original - imagehash.phash(compressed),
                             original - imagehash.phash(rotated)))
    return pd.DataFrame(rows, columns=["path", "jpeg85_distance", "rot90_distance"])


def group_images(frame: pd.DataFrame, confirmed: list[tuple[str, str]]) -> pd.DataFrame:
    """Join exact, pixel, genuine specimen and reviewed edges transitively."""
    result = frame.copy()
    valid = result[result.error.eq("")]
    parent = {name: name for name in valid.path}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def union(a: str, b: str) -> None:
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    for field in ("sha256", "pixel_sha256", "specimen_id"):
        for _, rows in valid[valid[field].fillna("").ne("")].groupby(field):
            paths = rows.path.tolist()
            for p in paths[1:]:
                union(paths[0], p)
    for a, b in confirmed:
        union(a, b)
    result["group_id"] = result.path.map(
        {p: sha256(find(p).encode()).hexdigest()[:16] for p in parent})
    groups = result.groupby("group_id")
    result["group_size"] = groups.path.transform("size").fillna(0).astype(int)
    result["conflict"] = groups.label.transform("nunique").gt(1)
    result["eligible"] = result.error.eq("") & ~result.conflict
    return result
