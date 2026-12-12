"""Read common settings and an optional model profile."""

from math import isclose
from typing import Any

import yaml

from .paths import CONFIGS

PROFILES = ("baseline", "mobilenetv2", "efficientnetv2")


def load_config(profile: str = "default") -> dict[str, Any]:
    """Load a fresh configuration independently of the working directory."""
    if profile not in ("default", *PROFILES):
        raise ValueError(f"Unknown profile: {profile}")
    config = yaml.safe_load((CONFIGS / "default.yaml").read_text(encoding="utf-8"))
    if profile != "default":
        overlay = yaml.safe_load((CONFIGS / f"{profile}.yaml").read_text(encoding="utf-8"))
        if set(overlay) != {"model"}:
            raise ValueError("Profiles must define only the model section")
        config.update(overlay)
    data = config["data"]
    if len(data["classes"]) != data["num_classes"] or len(set(data["classes"])) != 3:
        raise ValueError("Expected three distinct potato classes")
    fractions = config["split"]["fractions"]
    if (set(fractions) != {"train", "validation", "test"}
            or min(fractions.values()) <= 0 or not isclose(sum(fractions.values()), 1)):
        raise ValueError("Invalid split fractions")
    runtime = config["runtime"]
    if runtime["batch_size"] < 1 or runtime["num_workers"] < 0:
        raise ValueError("Invalid loader settings")
    return config
