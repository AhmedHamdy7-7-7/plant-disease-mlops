"""Synthetic, offline checks. No MLflow writes or test-image access."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src.data import CLASSES
from src.data.loaders import class_weights
from src.evaluation.final import prediction_frame, score
from src.evaluation.selection import checked_json, rank
from src.data.archive import digest
from src.models import TARGET, build_model, counts, load_checkpoint, save_checkpoint, set_stage
from src.training.engine import Best, metrics, epoch
from src.utils.config import PROFILES

torch.set_num_threads(2)


@pytest.mark.parametrize("profile", PROFILES)
def test_model_and_portable_roundtrip(profile, tmp_path):
    model = build_model(profile).eval()
    x = torch.rand(2, 3, 224, 224)
    assert isinstance(model.get_submodule(TARGET[profile]), nn.Conv2d)
    with torch.inference_mode():
        logits = model(x)
        assert logits.shape == (2, 3)
        path = tmp_path / "state.pt"
        save_checkpoint(path, model, profile)
        loaded = load_checkpoint(path)
        assert not loaded.training
        assert next(loaded.parameters()).device.type == "cpu"
        torch.testing.assert_close(loaded(x), logits)


def test_unknown_profile():
    with pytest.raises(ValueError):
        build_model("resnet")


@pytest.mark.parametrize("profile", PROFILES[1:])
def test_transfer_stages(profile):
    model = build_model(profile)
    early_bn = next(m for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    first = early_bn.running_mean.clone()
    set_stage(model, profile, "frozen")
    assert counts(model)["trainable"] == sum(p.numel() for p in model.classifier.parameters())
    model(torch.rand(2, 3, 224, 224)).sum().backward()
    assert not early_bn.training
    assert torch.equal(first, early_bn.running_mean)
    assert not model.get_submodule(TARGET[profile]).weight.requires_grad
    assert all(p.grad is not None for p in model.classifier.parameters())
    set_stage(model, profile, "fine_tune")
    assert model.get_submodule(TARGET[profile]).weight.requires_grad
    assert not early_bn.training and not early_bn.weight.requires_grad
    assert counts(model)["trainable"] < counts(model)["parameters"]


def test_metrics_and_weighted_epoch():
    weights = class_weights(pd.DataFrame({"split": ["train"]*4, "target": [0, 0, 1, 2]}))
    loss = nn.CrossEntropyLoss(weight=weights)
    logits = torch.tensor([[3., 0, 0], [0., 3, 0], [0., 0, 3], [0., 0, 3]])
    labels = torch.tensor([0, 0, 1, 2])
    images = logits[:, :, None, None]
    result, report = epoch(nn.Flatten(), [(images[:3], labels[:3]), (images[3:], labels[3:])],
                           loss, torch.device("cpu"), False)
    assert result["loss"] == pytest.approx(float(loss(logits, labels)))
    assert result["accuracy"] == .5
    assert report[CLASSES[1]]["recall"] == 0
    assert metrics([0, 1, 2], [0, 1, 2])["macro_f1"] == 1


def test_stage_stopping_and_global_best():
    global_best, frozen, fine = Best(), Best(), Best()
    for value in [.8, .9, .9, .89, .88]:
        frozen.update(value)
        global_best.update(value)
    assert frozen.stale == 3 and fine.stale == 0
    assert fine.update(.85)
    assert not global_best.update(.85)
    assert global_best.score == .9
    with pytest.raises(ValueError):
        global_best.update(float("nan"))


def test_ranking_and_tie_break():
    rows = [dict(profile=p, seed=s, run_id=f"{p}-{s}", parameters=10+i,
                 checkpoint_bytes=100, duration_s=1, best_val_macro_f1=.9 if i else .8,
                 best_val_accuracy=.75, test_accuracy=1 if not i else .5)
            for i,p in enumerate(PROFILES) for s in [42, 123, 2026]]
    frame = pd.DataFrame(rows)
    table = rank(frame)
    assert list(table.profile) == ["mobilenetv2", "efficientnetv2", "baseline"]
    assert table.seed.tolist() == [42, 42, 42]
    with pytest.raises(ValueError):
        rank(frame.iloc[:-1])


def test_frozen_integrity(tmp_path):
    path = tmp_path / "selection.json"
    path.write_text("{}")
    path.with_suffix(".sha256").write_text(digest(path))
    assert checked_json(path) == {}
    path.write_text('{"changed": true}')
    with pytest.raises(ValueError):
        checked_json(path)


def test_gate_before_loading(monkeypatch):
    from src.evaluation import final
    def reject():
        raise ValueError("unsealed")
    monkeypatch.setattr(final, "verify", reject)
    monkeypatch.setattr(final, "read_partition", lambda *args, **kwargs: pytest.fail("test opened"))
    with pytest.raises(ValueError, match="unsealed"):
        final.evaluate()


def test_aligned_probabilities():
    data = pd.DataFrame(dict(sha256=list("abc"), path=list("xyz"), target=[0, 1, 2], label=CLASSES))
    item = dict(architecture="fixture", profile="baseline", seed=42, run_id="unit")
    predictions = prediction_frame(data, np.eye(3), item)
    assert predictions.correct.all()
    scores, report = score(predictions)
    assert scores["roc_auc_ovr"] == 1
    assert report["raw"] == np.eye(3).tolist()
    with pytest.raises(ValueError):
        prediction_frame(data, np.ones((3,3)), item)
    with pytest.raises(ValueError):
        prediction_frame(data.assign(label="bad"), np.eye(3), item)
