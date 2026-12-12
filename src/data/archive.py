"""Read the original Kaggle ZIP and extract only one verified potato tree."""

from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from . import CLASSES, RAW, METRICS


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def extract(archive: Path = RAW / "plantdisease.zip") -> dict:
    """Compare all matching folders by filename and bytes, rejecting partial mirrors."""
    with ZipFile(archive) as z:
        trees = {}
        for info in z.infolist():
            if info.is_dir():
                continue
            path = PurePosixPath(info.filename)
            if not set(path.parts).intersection(CLASSES):
                continue
            if path.parent.name not in CLASSES or any(c in path.name for c in ("\\", ":")):
                raise ValueError(f"Unexpected path {path}")
            root = path.parent.parent.as_posix()
            key = f"{path.parent.name}/{path.name}"
            tree = trees.setdefault(root, {})
            if key in tree:
                raise ValueError(f"Repeated ZIP entry {path}")
            tree[key] = (info, sha256(z.read(info)).hexdigest())

        if not trees:
            raise ValueError("No potato folders found")
        chosen = min(trees, key=lambda name: (len(name), name))
        files = trees[chosen]
        if {k.split("/")[0] for k in files} != set(CLASSES):
            raise ValueError("Incomplete potato tree")
        signature = {k: v[1] for k, v in files.items()}
        for root, tree in trees.items():
            if {k: v[1] for k, v in tree.items()} != signature:
                raise ValueError(f"Nonidentical trees require review: {chosen}, {root}")

        target = archive.parent / "potato"
        existing = {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()}
        if existing - files.keys():
            raise ValueError("Unexpected files under potato/")
        for key, (info, checksum) in files.items():
            path = target / key
            if path.exists():
                if digest(path) != checksum:
                    raise ValueError(f"Raw file differs from archive: {path}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(z.read(info))
        return {"archive_sha256": digest(archive), "trees": {k: len(v) for k,v in trees.items()},
                "selected_tree": chosen, "source": "https://www.kaggle.com/datasets/emmarex/plantdisease",
                "sidecar_files": [n for n in z.namelist() if n.lower().endswith(
                    (".txt", ".json", ".csv", ".xml", ".xlsx"))][:20]}


if __name__ == "__main__":
    import json

    source = json.loads((METRICS / "source.json").read_text())
    if digest(RAW / "plantdisease.zip") != source["archive_sha256"]:
        raise ValueError("Archive digest mismatch. Check the Kaggle version.")
    print(extract())
