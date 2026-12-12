"""Small synthetic fixtures exercise failure cases without touching the held-out data."""

from zipfile import ZipFile

import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data import CLASSES
from src.data.archive import extract
from src.data.audit import candidates, group_images, inspect_image
from src.data.loaders import LeafImages, class_weights, preprocessing
from src.data.split import allocate, check_split, read_partition, seal
from src.utils.config import load_config


def inventory():
    rows = []
    for idx, label in enumerate(CLASSES):
        for j in range(20):
            p = f"{idx}-{j}.jpg"
            rows.append(dict(path=p, target=idx, label=label, sha256=p, pixel_sha256=p,
                             specimen_id="", error="", phash="0000000000000000"))
    return pd.DataFrame(rows)


def test_mirrors(tmp_path):
    path = tmp_path / "example.zip"
    with ZipFile(path, "w") as z:
        for root in ("a", "b/a"):
            for name in CLASSES:
                z.writestr(f"{root}/{name}/x.jpg", b"same")
    assert extract(path)["selected_tree"] == "a"
    assert len(list(tmp_path.rglob("*.jpg"))) == 3
    with ZipFile(path, "a") as z:
        z.writestr(f"a/{CLASSES[0]}/extra.jpg", b"other")
    with pytest.raises(ValueError, match="Nonidentical"):
        extract(path)


def test_corrupt_and_pixel_identity(tmp_path):
    folder = tmp_path / CLASSES[0]
    folder.mkdir()
    im = Image.new("RGB", (8, 8), "red")
    im.save(folder / "a.png")
    im.save(folder / "b.bmp")
    (folder / "c.jpg").write_bytes(b"truncated")
    rows = pd.DataFrame([inspect_image(folder / name, tmp_path)
                         for name in ("a.png", "b.bmp", "c.jpg")])
    grouped = group_images(rows, [])
    assert grouped.eligible.tolist() == [True, True, False]
    assert grouped.group_size.tolist() == [2, 2, 0]
    assert grouped.sha256.nunique() == 3


def test_transitive_conflict_and_candidates():
    data = inventory()
    data.loc[1, "sha256"] = data.loc[0, "sha256"]
    data.loc[2, "pixel_sha256"] = data.loc[1, "pixel_sha256"]
    data.loc[[2, 3], "specimen_id"] = "documented"
    data.loc[4, "phash"] = "ffffffffffffffff"
    assert len(candidates(data.iloc[:5])) == 6
    result = group_images(data, [(data.path[3], data.path[20])])
    assert result.conflict.sum() == 5
    assert result.eligible.sum() == 55
    assert result.group_size[4] == 1


def test_split_and_seal(tmp_path):
    data = inventory()
    data.loc[[1, 2], "specimen_id"] = "one"
    data = group_images(data, [])
    cfg = load_config()["split"]
    a = allocate(data, cfg["seed"], cfg["fractions"])
    b = allocate(data.sample(frac=1, random_state=9), 42, cfg["fractions"])
    pd.testing.assert_frame_equal(a, b)
    assert a.split.value_counts().to_dict() == {"train": 42, "validation": 9, "test": 9}
    assert a.loc[[1, 2], "split"].nunique() == 1
    folder = tmp_path / "sealed"
    seal(a, cfg, folder)
    with pytest.raises(FileExistsError):
        seal(a, cfg, folder)
    with pytest.raises(ValueError, match="locked"):
        read_partition("test", folder)
    assert len(read_partition("train", folder)) == 42
    path = folder / "train.csv"
    path.chmod(0o644)
    path.write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        read_partition("train", folder)


@pytest.mark.parametrize("field", ["path", "group_id", "sha256", "pixel_sha256", "specimen_id"])
def test_overlap_rejected(field):
    data = group_images(inventory(), [])
    assigned = allocate(data, 42, load_config()["split"]["fractions"])
    first, second = [assigned[assigned.split == part].index[0] for part in ("train", "validation")]
    assigned.loc[[first, second], field] = "crossing"
    with pytest.raises(ValueError, match="Overlap|Repeated"):
        check_split(data, assigned)


def test_weights():
    data = inventory().iloc[[0, 1, 2, 20, 21, 40]].assign(split="train")
    torch.testing.assert_close(class_weights(data), torch.tensor([2/3, 1., 2.]))
    with pytest.raises(ValueError):
        class_weights(data.assign(split="validation"))
    with pytest.raises(ValueError):
        class_weights(data.iloc[:-1])


def test_larger_components_are_distributed():
    frame = inventory()
    frame["specimen_id"] = [str(i // 2) for i in range(len(frame))]
    grouped = group_images(frame, [])
    result = allocate(grouped, 42, load_config()["split"]["fractions"])
    assert result.groupby("specimen_id").split.nunique().eq(1).all()
    assert result.groupby("split").group_id.nunique().min() >= 3


@pytest.mark.parametrize("profile", ["baseline", "mobilenetv2", "efficientnetv2"])
def test_loader_and_labels(profile, tmp_path):
    data = inventory().iloc[[0, 20, 40]].assign(split="validation")
    for path in data.path:
        Image.new("L", (32, 32), 255).save(tmp_path / path)
    samples = LeafImages(data, profile, tmp_path)
    batch, labels = next(iter(DataLoader(samples, batch_size=3)))
    assert labels.tolist() == [0, 1, 2]
    assert batch.shape == (3, 3, 224, 224)
    torch.testing.assert_close(batch[0], samples[0][0])
    torch.testing.assert_close(batch[0, :, 0, 0], (1-torch.tensor([.485, .456, .406])) /
                               torch.tensor([.229, .224, .225]))
    assert len(preprocessing(profile, True).transforms) > len(samples.transform.transforms)
    with pytest.raises(ValueError, match="mapping"):
        LeafImages(data.assign(target=1), profile, tmp_path)


def test_revised_budget():
    cfg = load_config("baseline")
    assert cfg["model"]["scratch"]["epochs"] == 15
    assert cfg["runtime"]["fallback_batch_size"] == 8
    train = cfg["training"]
    assert (train["frozen"]["epochs"], train["fine_tune"]["epochs"], train["patience"]) == (5, 10, 3)
