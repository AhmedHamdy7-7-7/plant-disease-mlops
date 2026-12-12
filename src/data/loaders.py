"""RGB inputs and training-only statistics for the three model profiles."""

from pathlib import Path

import pandas as pd
import timm
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import MobileNet_V2_Weights

from src.utils.config import load_config
from src.utils.runtime import seed_everything, seed_worker
from . import CLASSES, RAW
from .split import read_partition


def preprocessing(profile: str, train: bool) -> T.Compose:
    """Use each pretrained normalization and retain the full leaf at 224 pixels."""
    cfg = load_config(profile)
    if profile == "efficientnetv2":
        spec = timm.get_pretrained_cfg(cfg["model"]["weights"])
        mean, std = spec.mean, spec.std
        interpolation = T.InterpolationMode(spec.interpolation)
    elif profile in ("baseline", "mobilenetv2"):
        # The scratch reference uses the same fixed normalization as MobileNetV2.
        weights = load_config("mobilenetv2")["model"]["weights"].split(".")[-1]
        spec = MobileNet_V2_Weights[weights].transforms()
        mean, std, interpolation = spec.mean, spec.std, spec.interpolation
    else:
        raise ValueError("Choose a model profile")
    steps = [T.Resize(cfg["data"]["image_size"], interpolation=interpolation, antialias=True)]
    if train:
        steps += [T.RandomHorizontalFlip(), T.ColorJitter(brightness=0.06, contrast=0.06)]
    return T.Compose([*steps, T.ToTensor(), T.Normalize(mean, std)])


def class_weights(train: pd.DataFrame) -> torch.Tensor:
    """Return N/(K*n_c) in canonical target order, rejecting mixed partitions."""
    if not train.split.eq("train").all() or set(train.target) != set(range(len(CLASSES))):
        raise ValueError("Expected all classes and training rows only")
    counts = torch.tensor(train.target.value_counts().sort_index().to_numpy(), dtype=torch.float32)
    return len(train) / (len(CLASSES) * counts)


class LeafImages(Dataset):
    def __init__(self, rows: pd.DataFrame, profile: str, root: Path = RAW):
        if rows.split.nunique() != 1 or rows.empty:
            raise ValueError("Expected one partition")
        if not rows.label.map(dict(zip(CLASSES, range(len(CLASSES))))).eq(rows.target).all():
            raise ValueError("Unexpected label mapping")
        self.samples = list(zip(rows.path, rows.target))
        self.root = root
        self.transform = preprocessing(profile, train=rows.split.iloc[0] == "train")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, target = self.samples[index]
        with Image.open(self.root / path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            return self.transform(rgb), int(target)


def make_loader(profile: str, split: str, seed: int = 42, *, batch_size: int | None = None,
                workers: int | None = None, final_evaluation: bool = False) -> DataLoader:
    """Pass batch_size=8 for the memory fallback. Test requires explicit final access."""
    runtime = load_config(profile)["runtime"]
    rows = read_partition(split, final_evaluation=final_evaluation)
    return DataLoader(LeafImages(rows, profile), shuffle=split == "train",
                      batch_size=runtime["batch_size"] if batch_size is None else batch_size,
                      num_workers=runtime["num_workers"] if workers is None else workers,
                      generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_worker,
                      pin_memory=runtime["device"] != "cpu" and torch.cuda.is_available())


def smoke(profile: str) -> dict:
    """Check an actual training batch against RGB bounds after undoing normalization."""
    seed_everything(42)
    loader = make_loader(profile, "train")
    images, labels = next(iter(loader))
    norm = loader.dataset.transform.transforms[-1]
    restored = images * torch.tensor(norm.std)[None, :, None, None] + torch.tensor(norm.mean)[None, :, None, None]
    if images.shape != (loader.batch_size, 3, 224, 224) or not torch.isfinite(images).all():
        raise ValueError("Unexpected tensor shape or values")
    if restored.min() < -1e-5 or restored.max() > 1.00001 or not torch.isin(labels, torch.arange(3)).all():
        raise ValueError("Unexpected normalization or labels")
    return {"profile": profile, "shape": list(images.shape), "targets": labels.tolist(),
            "normalized_range": [float(images.min()), float(images.max())],
            "mean": list(norm.mean), "std": list(norm.std),
            "weights": class_weights(read_partition("train")).tolist()}
