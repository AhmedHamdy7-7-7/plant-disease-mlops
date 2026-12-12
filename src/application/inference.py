from dataclasses import dataclass
from time import perf_counter

import torch

from src.data.loaders import preprocessing
from . import LABELS


@dataclass(frozen=True)
class Prediction:
    index: int
    probabilities: tuple
    milliseconds: float

    @property
    def label(self):
        return LABELS[self.index]


def prepare(image, provider):
    return preprocessing(provider.profile, False)(image).unsqueeze(0).to(provider.device)


@torch.inference_mode()
def predict(image, provider):
    with provider.lock:
        x = prepare(image, provider)
        if provider.device == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        logits = provider.model(x)
        if provider.device == "cuda":
            torch.cuda.synchronize()
        elapsed = (perf_counter()-start)*1000
        if logits.shape != (1, 3) or not torch.isfinite(logits).all():
            raise ValueError("Expected three finite logits.")
        p = logits.float().softmax(1)[0].cpu()
        return Prediction(int(p.argmax()), tuple(p.tolist()), elapsed)


def agree(first, second):
    return first.index == second.index
