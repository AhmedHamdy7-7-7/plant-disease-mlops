"""Small, offline regression checks. No field data or checkpoint required."""
from threading import RLock
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from torchvision.models import mobilenet_v2

from src.application.explanations import METHODS, MOBILE_LAYERS, explain, gradcam, panels, relevance
from src.application.inference import prepare
from src.models import TARGET


@pytest.fixture(scope="module")
def mobile():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        net = mobilenet_v2(weights=None, num_classes=3).eval().requires_grad_(False)
    return SimpleNamespace(model=net, lock=RLock(), device="cpu", profile="mobilenetv2")


@pytest.fixture(scope="module")
def image():
    pixels = np.zeros((70, 135, 3), np.uint8)
    pixels[:35, :60, 0] = 255
    pixels[35:, 60:, 2] = 255
    return Image.fromarray(pixels)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("layer,side", MOBILE_LAYERS.items())
def test_native_grid_and_cleanup(mobile, image, method, layer, side):
    mod = mobile.model.get_submodule(layer)
    assert isinstance(mod, torch.nn.Conv2d)
    x = prepare(image, mobile)
    before = mobile.model(x)
    cam, native, constant = explain(image, mobile, 1, method, layer)
    assert native.shape == (side, side) and cam.shape == (224, 224)
    assert np.isfinite(cam).all() and 0 <= cam.min() <= cam.max() <= 1
    assert not mod._forward_hooks and not mod._backward_hooks
    assert torch.equal(before, mobile.model(x))
    assert all(p.grad is None for p in mobile.model.parameters())


def test_default_and_failure_cleanup(mobile, image, monkeypatch):
    assert METHODS[0] == "Grad-CAM" and TARGET["mobilenetv2"] == "features.18.0"
    assert list(MOBILE_LAYERS.values()) == [7, 14, 28]
    cam, _, constant = explain(image, mobile, 0)
    if constant:
        with pytest.raises(ValueError, match="spatially varying"):
            gradcam(image, mobile, 0)
    else:
        np.testing.assert_array_equal(gradcam(image, mobile, 0), cam)
    with pytest.raises(ValueError, match="Incompatible"):
        explain(image, mobile, 0, layer_name="features.1")
    with pytest.raises(ValueError, match="Unknown CAM"):
        explain(image, mobile, 0, "invalid")
    assert not mobile.model.get_submodule("features.18.0")._forward_hooks


def test_gradcam_plus_signed_epsilon():
    # Sum A = -3000, G = 0.001 makes the unregularized denominator -1e-6.
    a = torch.tensor([[[[-3001., 1.]]]], dtype=torch.float64)
    g = torch.tensor([[[[.001, 0.]]]], dtype=torch.float64)
    result = relevance(a, g, "Grad-CAM++")
    torch.testing.assert_close(result, torch.tensor([[[[1.5005, 0.]]]], dtype=a.dtype))


def test_channel_weighting():
    a = torch.tensor([[[[2., 1.]], [[1., 3.]]]])
    g = torch.tensor([[[[2., -1.]], [[-1., 2.]]]])
    for method, expected in [("Grad-CAM", [1.5, 2.]), ("LayerCAM", [4., 6.]), ("HiResCAM", [3., 5.])]:
        torch.testing.assert_close(relevance(a, g, method).flatten(), torch.tensor(expected))


def test_overlay_matches_rgb_input(mobile, image):
    mask = np.zeros((224, 224), np.float32)
    mask[:112, :100] = 1
    base, heat, overlay = panels(image, mobile.profile, mask, .5)
    assert base.getpixel((1, 1)) == (255, 0, 0)
    assert base.getpixel((220, 220)) == (0, 0, 255)
    rgb = prepare(image, mobile)[0].permute(1, 2, 0).numpy()
    decoded = np.rint((rgb * [.229, .224, .225] + [.485, .456, .406])*255)
    np.testing.assert_array_equal(decoded, np.asarray(base))
    assert heat.getpixel((1, 1))[0] > heat.getpixel((220, 220))[0]
    assert overlay.tobytes() == Image.blend(base, heat, .5).tobytes()
