"""Potato image inventory and input pipeline."""

from src.utils.config import load_config
from src.utils.paths import DATA, OUTPUTS

CLASSES = tuple(load_config()["data"]["classes"])
RAW = DATA / "raw"
MANIFESTS = DATA / "manifests"
METRICS = OUTPUTS / "metrics"
FIGURES = OUTPUTS / "figures"
