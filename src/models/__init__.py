"""Three classifiers sharing the frozen potato label order."""

from pathlib import Path
from urllib.parse import urlparse

import timm
import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from src.data import CLASSES
from src.data.archive import digest
from src.utils.config import load_config
from src.utils.paths import ROOT

TARGET = {"baseline": "features.2.0", "mobilenetv2": "features.18.0",
          "efficientnetv2": "conv_head"}


class LeafCNN(nn.Module):
    """Three local feature blocks and a global average pooling classifier."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(*[
            nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                          nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
            for i, o in [(3, 16), (16, 32), (32, 64)]
        ])
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                        nn.Dropout(0.3), nn.Linear(64, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def weight_url(profile: str) -> str:
    key = load_config(profile)["model"]["weights"]
    if profile == "mobilenetv2":
        return MobileNet_V2_Weights[key.split(".")[1]].url
    return timm.get_pretrained_cfg(key).url


def weight_file(profile: str) -> Path:
    url = weight_url(profile)
    path = ROOT / "tmp" / "weights" / Path(urlparse(url).path).name
    if not digest(path).startswith(path.stem.split("-")[-1]):
        raise ValueError(f"Unexpected ImageNet weight digest for {path.name}")
    return path


def build_model(profile: str, pretrained: bool = False) -> nn.Module:
    """Verify and strictly restore all ImageNet tensors before replacing the head."""
    if profile == "baseline":
        return LeafCNN()
    if profile == "mobilenetv2":
        model = mobilenet_v2(weights=None)
    elif profile == "efficientnetv2":
        model = timm.create_model(load_config(profile)["model"]["weights"], pretrained=False)
    else:
        raise ValueError(profile)
    if pretrained:
        state = torch.load(weight_file(profile), weights_only=True, map_location="cpu")
        model.load_state_dict(state, strict=True)
    if profile == "mobilenetv2":
        model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    else:
        model.reset_classifier(len(CLASSES))
    return model


def set_stage(model: nn.Module, profile: str, stage: str) -> None:
    """Call before every training epoch. Frozen BN and dropout remain in eval mode."""
    if profile == "baseline" and stage == "scratch":
        model.requires_grad_(True).train()
        return
    if profile == "baseline" or stage not in ("frozen", "fine_tune"):
        raise ValueError("Incompatible stage")
    model.requires_grad_(False).eval()
    model.classifier.requires_grad_(True).train()
    if stage == "fine_tune":
        modules = ([model.features[-2], model.features[-1]] if profile == "mobilenetv2"
                   else [model.blocks[-1], model.conv_head, model.bn2])
        for module in modules:
            module.requires_grad_(True).train()


def counts(model: nn.Module) -> dict:
    return {"parameters": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def save_checkpoint(path: Path, model: nn.Module, profile: str, **metadata) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(dict(profile=profile, classes=list(CLASSES), state=model.state_dict(),
                    target_layer=TARGET[profile], **metadata), tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, device: str = "cpu") -> nn.Module:
    """Load without network, MLflow, training data or ImageNet files."""
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["classes"] != list(CLASSES):
        raise ValueError("Class order mismatch")
    model = build_model(saved["profile"])
    model.load_state_dict(saved["state"])
    return model.to(device).eval()
