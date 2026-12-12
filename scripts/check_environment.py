"""Run from the repository root with python -m scripts.check_environment."""

import json
import platform
import shutil
import subprocess
import sys
from importlib import import_module
from importlib.metadata import version

from src.utils.config import load_config

PACKAGES = {
    "torch": "torch", "torchvision": "torchvision", "timm": "timm",
    "numpy": "numpy", "pandas": "pandas", "scikit-learn": "sklearn",
    "Pillow": "PIL.Image", "ImageHash": "imagehash", "opencv-python": "cv2",
    "matplotlib": "matplotlib.pyplot", "seaborn": "seaborn", "mlflow": "mlflow",
    "PyYAML": "yaml", "jupyter": "jupyter_core", "jupyterlab": "jupyterlab",
    "pytest": "pytest",
}


def verify_weights() -> dict[str, str]:
    """Resolve registered ImageNet metadata offline without fetching parameters."""
    import timm
    from torchvision.models import get_model_weights

    mobile = load_config("mobilenetv2")["model"]
    efficient = load_config("efficientnetv2")["model"]
    enum = get_model_weights(mobile["architecture"])
    name, member = mobile["weights"].split(".")
    if enum.__name__ != name or len(enum[member].meta["categories"]) != 1000:
        raise ValueError("Invalid MobileNetV2 weights")
    tag = efficient["weights"]
    if tag not in timm.list_models(pretrained=True, include_tags=True):
        raise ValueError(f"Missing pretrained model {tag}")
    cfg = timm.get_pretrained_cfg(tag)
    if cfg.architecture != efficient["architecture"] or cfg.num_classes != 1000:
        raise ValueError("Unexpected timm architecture or label space")
    return {mobile["weights"]: enum[member].url, tag: cfg.hf_hub_id or cfg.url}


def diagnostics() -> dict:
    """Collect import failures, driver information and a small runtime check."""
    errors = []
    report = {"python": sys.version, "executable": sys.executable,
              "platform": platform.platform(), "errors": errors, "packages": {}}
    for command in (["git", "--version"], ["nvidia-smi", "--query-gpu=name,driver_version,memory.free,memory.total",
                                          "--format=csv"]):
        key = command[0]
        if shutil.which(key):
            result = subprocess.run(command, capture_output=True, text=True, timeout=15)
            report[key] = (result.stdout or result.stderr).strip()
        else:
            report[key] = "missing"
            if key == "git":
                errors.append("Git missing")
    for package, module in PACKAGES.items():
        try:
            import_module(module)
            report["packages"][package] = version(package)
        except Exception as exc:
            errors.append(f"{package}: {exc}")
    if "torch" in report["packages"]:
        try:
            import torch
            from src.utils.runtime import select_device, use_amp

            device = select_device(load_config()["runtime"]["device"])
            report.update(cuda_available=torch.cuda.is_available(), cuda_build=torch.version.cuda,
                          device=str(device), amp=use_amp(device))
            report["tensor_check"] = torch.ones(2, device=device).sum().item()
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                report.update(gpu=torch.cuda.get_device_name(), free_mib=free // 2**20,
                              total_mib=total // 2**20)
            report["weights"] = verify_weights()
        except Exception as exc:
            errors.append(f"Runtime: {exc}")
    return report


if __name__ == "__main__":
    info = diagnostics()
    print(json.dumps(info, indent=2))
    sys.exit(bool(info["errors"]))
