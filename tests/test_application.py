"""PotatoVision checks using only validation images and synthetic inputs."""
from io import BytesIO
import os

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from src.application import LABELS, PROFILES
from src.application.explanations import gradcam, panels
from src.application.image_validation import MAX_BYTES, decode
from src.application.inference import agree, predict, prepare
from src.application import model_provider as provider
from src.application.research_data import document, robustness, table
from src.data import CLASSES, RAW
from src.data.loaders import preprocessing
from src.data.split import read_partition
from src.models import TARGET
from src.utils.paths import ROOT


def encoded(mode="RGB", fmt="PNG", size=(56, 64), **kwargs):
    buf = BytesIO()
    Image.new(mode, size).save(buf, format=fmt, **kwargs)
    return buf.getvalue()


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "LA", "P"])
def test_decode_png(mode):
    im = decode(encoded(mode), "leaf.PNG")
    assert im.mode == "RGB" and im.size == (56, 64)
    if mode == "RGBA":
        assert im.getpixel((0, 0)) == (255, 255, 255)


def test_exif():
    exif = Image.Exif()
    exif[274] = 6
    assert decode(encoded(fmt="JPEG", exif=exif), "leaf.JpEg").size == (64, 56)


@pytest.mark.parametrize("data,name", [
    (b"damaged", "bad.jpg"), (encoded()[:24], "bad.png"),
    (encoded(), "bad.jpg"), (encoded(), "bad.gif"),
    (encoded(size=(31, 128)), "tiny.png"), (encoded("CMYK", "JPEG"), "cmyk.jpg"),
    (encoded(size=(8193, 32)), "long.png"), (b"", "empty.jpg")])
def test_reject_invalid(data, name):
    with pytest.raises(ValueError):
        decode(data, name)


def test_reject_oversize():
    with pytest.raises(ValueError, match="10 MiB"):
        decode(bytes(MAX_BYTES+1), "leaf.png")


@pytest.fixture(scope="module")
def leaf():
    path = RAW / read_partition("validation").path.iloc[0]
    return decode(path.read_bytes(), path.name)


@pytest.fixture(scope="module", params=list(PROFILES))
def local(request):
    return provider.provide(request.param, "cpu", "checkpoint")


def test_native_preprocessing_and_probabilities(local, leaf):
    row = provider.selection(local.role)
    assert row["mapping"] == dict(zip(CLASSES, range(3)))
    assert LABELS == ("Early blight", "Late blight", "Healthy")
    x = prepare(leaf, local)
    assert x.device.type == "cpu" and x.shape == (1, 3, 224, 224)
    torch.testing.assert_close(x[0], preprocessing(local.profile, False)(leaf))
    result = predict(leaf, local)
    assert len(result.probabilities) == 3
    assert sum(result.probabilities) == pytest.approx(1)
    assert min(result.probabilities) >= 0
    assert result.label == LABELS[np.argmax(result.probabilities)]
    assert result.milliseconds > 0 and local.parameters == row["parameters"]
    np.testing.assert_allclose(result.probabilities, local.model(x)[0].softmax(0).numpy(), atol=1e-6)


def test_real_gradcam_preserves_model(local, leaf):
    layer = local.model.get_submodule(TARGET[local.profile])
    before = {key: tensor.clone() for key, tensor in local.model.state_dict().items()}
    hooks = len(layer._forward_hooks)
    cam = gradcam(leaf, local, predict(leaf, local).index)
    assert cam.shape == (224, 224) and np.isfinite(cam).all()
    assert cam.min() == 0 and cam.max() == 1
    original, heat, overlay = panels(leaf, local.profile, cam, 0)
    assert original.tobytes() == overlay.tobytes() and heat.size == original.size == (224, 224)
    assert not local.model.training and len(layer._forward_hooks) == hooks
    assert all(torch.equal(tensor, before[k]) for k, tensor in local.model.state_dict().items())
    assert all(p.grad is None for p in local.model.parameters())


def test_invalid_cam_cleanup(local, leaf, monkeypatch):
    layer = local.model.get_submodule(TARGET[local.profile])
    hooks = len(layer._forward_hooks)
    monkeypatch.setattr(torch.autograd, "grad", lambda y, x: (torch.zeros_like(x),))
    with pytest.raises(ValueError, match="positive evidence"):
        gradcam(leaf, local, 1)
    assert len(layer._forward_hooks) == hooks


def test_fallback_and_agreement(leaf, monkeypatch):
    def offline(*args):
        raise ConnectionError
    monkeypatch.setattr(provider, "registry", offline)
    models = [provider.provide(role, override=ROOT/provider.selection(role)["checkpoint"]) for role in PROFILES]
    assert all(m.source.startswith("Checkpoint") and m.notice for m in models)
    a, b = [predict(leaf, m) for m in models]
    assert agree(a, b) == (a.label == b.label)
    with pytest.raises(provider.ModelUnavailable, match="MLflow"):
        provider.provide("challenger", mode="registry")


def test_fail_closed(tmp_path):
    bad = tmp_path/"bad.pt"
    bad.write_bytes(b"bad data")
    for path in (tmp_path/"missing.pt", bad, ROOT/provider.selection("challenger")["checkpoint"]):
        with pytest.raises(provider.ModelUnavailable, match="POTATOVISION_CHAMPION"):
            provider.provide("champion", mode="checkpoint", override=path)
    with pytest.raises(ValueError):
        provider.provide("unregistered")


def test_mapping_rejected(monkeypatch):
    selection = provider.checked_json(provider.FREEZE)
    selection["mapping"][CLASSES[0]] = 2
    monkeypatch.setattr(provider, "checked_json", lambda path: selection)
    with pytest.raises(ValueError):
        provider.selection("champion")


@pytest.mark.skipif(os.getenv("CHECK_MLFLOW") != "1", reason="Local registry required")
def test_live_registry_matches_portable(local, leaf):
    remote = provider.provide(local.role, mode="registry")
    assert remote.source.startswith("MLflow")
    np.testing.assert_allclose(predict(leaf, local).probabilities, predict(leaf, remote).probabilities, atol=1e-6)
    assert np.isfinite(gradcam(leaf, remote, predict(leaf, remote).index)).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_inference(local, leaf):
    gpu = provider.provide(local.role, "cuda", "checkpoint")
    a, b = predict(leaf, local), predict(leaf, gpu)
    assert agree(a, b)
    np.testing.assert_allclose(a.probabilities, b.probabilities, atol=.001)
    assert np.isfinite(gradcam(leaf, gpu, b.index)).all()


def test_artifact_tables(tmp_path):
    audit = document("metrics/audit.json")
    dist = table("metrics/split_distribution.csv", ["train", "validation", "test"])
    assert dist[["train", "validation", "test"]].sum().to_dict() == audit["split_counts"]
    assert len(robustness()) == 50
    with pytest.raises(FileNotFoundError):
        document("absent.json", tmp_path)
    pd.DataFrame({"missing": [1]}).to_csv(tmp_path/"partial.csv", index=False)
    with pytest.raises(ValueError):
        table("partial.csv", ["accuracy"], tmp_path)


def test_application_entrypoint(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src.application import workspace
    monkeypatch.setattr(workspace, "samples", lambda: {})
    app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run()
    assert not app.exception
    assert any("Upload a potato leaf" in info.value for info in app.info)


def test_unavailable_dashboard_section():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string(
        "from src.application.dashboard import section\n"
        "with section('Study data','missing'):\n"
        "    raise FileNotFoundError()\n"
    ).run(timeout=30)
    assert not app.exception and "unavailable" in app.warning[0].value
