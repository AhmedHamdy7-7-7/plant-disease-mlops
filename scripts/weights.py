"""Download missing catalog files and verify compatibility without fitting."""
from pathlib import Path
from urllib.parse import urlparse

import torch

from src.models import TARGET, build_model, counts, weight_url, weight_file
from src.data.archive import digest
from src.utils.paths import ROOT

if __name__ == "__main__":
    for profile in TARGET:
        if profile != "baseline":
            url = weight_url(profile)
            file = ROOT / "tmp" / "weights" / Path(urlparse(url).path).name
            file.parent.mkdir(exist_ok=True, parents=True)
            if not file.exists():
                torch.hub.download_url_to_file(url, str(file), hash_prefix=file.stem.split("-")[-1])
            print(profile, digest(weight_file(profile)))
        model = build_model(profile, pretrained=True).eval()
        print(counts(model), model.get_submodule(TARGET[profile]))
        with torch.no_grad():
            assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 3)
