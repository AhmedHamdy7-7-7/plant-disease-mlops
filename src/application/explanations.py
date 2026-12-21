"""Class-specific Grad-CAM on the selected frozen eager model."""
import numpy as np
from matplotlib import colormaps
from PIL import Image
import torch
from torch.nn.functional import interpolate

from src.data.loaders import preprocessing
from src.models import TARGET
from .inference import prepare


METHODS = ("Grad-CAM", "Grad-CAM++", "LayerCAM", "HiResCAM")
MOBILE_LAYERS = {"features.18.0": 7, "features.14.conv.0.0": 14, "features.7.conv.0.0": 28}


def gradcam(image, provider, target):
    cam, native, constant = explain(image, provider, target)
    if constant:
        raise ValueError("No spatially varying positive evidence for this class.")
    return cam


def relevance(a, g, method):
    if method == "Grad-CAM":
        weights = g.mean((2, 3), keepdim=True)
    elif method == "Grad-CAM++":
        # First-gradient power approximation for a piecewise linear score.
        sq = g.square()
        denom = 2 * sq + a.sum((2, 3), keepdim=True) * sq * g
        # Signed pre-BN activations can give negative denominators. A positive
        # epsilon alone creates a pole near -epsilon and amplifies roundoff.
        eps = torch.copysign(torch.full_like(denom, 1e-6), denom)
        alpha = sq / (denom + eps)
        weights = (alpha * g.relu()).sum((2, 3), keepdim=True)
    elif method == "LayerCAM":
        weights = g.relu()
    elif method == "HiResCAM":
        weights = g
    else:
        raise ValueError("Unknown CAM method")
    return (weights * a).sum(1, keepdim=True).relu()


def explain(image, provider, target, method="Grad-CAM", layer_name=None):
    if target not in range(3):
        raise ValueError("Unknown class")
    model = provider.model
    with provider.lock, torch.enable_grad():
        model.eval()
        x = prepare(image, provider).requires_grad_(True)
        name = layer_name or TARGET[provider.profile]
        if name != TARGET[provider.profile] and not (provider.profile == "mobilenetv2" and name in MOBILE_LAYERS):
            raise ValueError("Incompatible layer")
        layer = model.get_submodule(name)
        features = []
        hook = layer.register_forward_hook(lambda module, inputs, output: features.append(output))
        try:
            logits = model(x)
            activation, = features
            grad, = torch.autograd.grad(logits[0, target], activation)
            native = relevance(activation.detach(), grad, method)
            cam = interpolate(native, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            span = cam.max()-cam.min()
            if not torch.isfinite(cam).all() or not torch.isfinite(logits).all():
                raise ValueError("Nonfinite attribution")
            raw = native[0, 0]
            if span <= 1e-10:
                return np.zeros((224, 224), np.float32), np.zeros(tuple(raw.shape), np.float32), True
            return ((cam-cam.min())/span).cpu().numpy(), ((raw-raw.min())/(raw.max()-raw.min())).cpu().numpy(), False
        finally:
            hook.remove()


def panels(image, profile, cam, alpha):
    if not 0 <= alpha <= 1 or cam.shape != (224, 224) or not np.isfinite(cam).all():
        raise ValueError("Invalid overlay")
    original = preprocessing(profile, False).transforms[0](image)
    heat = Image.fromarray(colormaps["inferno"](cam, bytes=True)[:, :, :3])
    return original, heat, Image.blend(original, heat, alpha)
