import random

import numpy as np
import pytest
import torch

from scripts.check_environment import verify_weights
from src.utils import config
from src.utils.paths import CONFIGS, DATA, OUTPUTS, ROOT
from src.utils.runtime import seed_everything, seed_worker, select_device, use_amp


def test_paths_and_fresh_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert (ROOT / "pyproject.toml").is_file()
    assert all(path.is_dir() for path in (CONFIGS, DATA, OUTPUTS))
    config.load_config()["training"]["seeds"].clear()
    assert config.load_config()["training"]["seeds"] == [42, 123, 2026]
    with pytest.raises(ValueError):
        config.load_config("../untrusted")


@pytest.mark.parametrize("profile,architecture", [
    ("baseline", "lightweight_cnn"),
    ("mobilenetv2", "mobilenet_v2"),
    ("efficientnetv2", "tf_efficientnetv2_b0"),
])
def test_profiles_share_protocol(profile, architecture):
    settings = config.load_config(profile)
    model = settings.pop("model")
    assert settings == config.load_config()
    assert model["architecture"] == architecture
    assert (model["weights"] is None) == (profile == "baseline")
    assert settings["split"]["seed"] == 42
    assert settings["training"]["selection_metric"] == "validation_macro_f1"


def test_invalid_split(tmp_path, monkeypatch):
    text = (CONFIGS / "default.yaml").read_text()
    (tmp_path / "default.yaml").write_text(text.replace("0.70", "0.90"))
    monkeypatch.setattr(config, "CONFIGS", tmp_path)
    with pytest.raises(ValueError, match="fractions"):
        config.load_config()


def test_repeatable_streams():
    def sample(seed):
        generator = seed_everything(seed)
        return (random.random(), np.random.rand(), torch.rand(1).item(),
                torch.rand(1, generator=generator).item())

    assert sample(42) == sample(42)
    assert all(a != b for a, b in zip(sample(42), sample(123)))
    with pytest.raises(ValueError):
        seed_everything(-1)


def test_worker_seed(monkeypatch):
    monkeypatch.setattr(torch, "initial_seed", lambda: 2**32 + 7)
    seed_worker(0)
    assert random.random() == random.Random(7).random()
    assert np.random.rand() == np.random.RandomState(7).rand()


def test_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device().type == "cpu"
    assert not use_amp(select_device())
    with pytest.raises(RuntimeError):
        select_device("cuda")
    with pytest.raises(ValueError):
        select_device("unknown")


def test_cuda_preference(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert select_device().type == "cuda"
    assert select_device("cpu").type == "cpu"
    assert not use_amp(select_device(), False)


def test_weight_catalog():
    weights = verify_weights()
    assert weights["tf_efficientnetv2_b0.in1k"]
    assert weights["MobileNet_V2_Weights.IMAGENET1K_V2"].endswith(".pth")
