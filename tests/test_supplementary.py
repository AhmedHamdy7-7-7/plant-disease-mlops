"""No fitting, registry updates or test image access."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from src.data.archive import digest
from src.data.split import VERSION, read_partition
from src.experiments import OUT
from src.experiments.ablation import intervention, reference
from src.experiments.calibration import aligned, held_out, reliability, scaled
from src.experiments.common import completed, folder, protocol, scores
from src.experiments.inference import perturb
from src.experiments.report import aggregate, differences
from src.mlops import FREEZE, read, verified_lock, write
from src.utils.paths import ROOT


def test_protocol(tmp_path):
    cfg = protocol()
    cfg["end_to_end"]["epochs"] = 0
    path = tmp_path/"invalid.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        protocol(path)


def test_original_manifest_fingerprints():
    state = read(OUT/"protected.json")
    assert verified_lock() == read(FREEZE)["split"]
    for path in [VERSION/"lock.json", *VERSION.glob("*.csv"), FREEZE]:
        assert digest(path) == state["sha256"][path.relative_to(ROOT).as_posix()]


@pytest.mark.parametrize("a,b,key", [("imagenet", "random", "pretrained"),
                                     ("staged", "unweighted", "weighted"),
                                     ("staged", "noaug", "augmentation"),
                                     ("staged", "head", "schedule")])
def test_single_change(a, b, key):
    left, right = intervention(a), intervention(b)
    assert {k for k in left if left[k] != right[k]} == {key}
    assert intervention("random")["schedule"] == "full"


def test_reference_rejects_changed_batch():
    frozen = read(FREEZE)
    ref = reference(frozen, 42)
    assert ref["run_id"] == frozen["champion"]
    ref["batch"] = 8
    with pytest.raises(ValueError):
        reference(frozen, 42)


def test_all_perturbations():
    image = Image.fromarray(np.random.default_rng(1).integers(0, 256, (128, 152, 3), dtype=np.uint8))
    before = image.tobytes()
    for key, values in protocol()["levels"].items():
        for value in values:
            out = perturb(image, key, value, 42)
            assert out.mode == "RGB" and out.size == image.size
            assert np.asarray(out).dtype == np.uint8
            assert out.tobytes() == perturb(image, key, value, 42).tobytes()
    assert image.tobytes() == before
    assert perturb(image, "noise", 5, 42).tobytes() != perturb(image, "noise", 5, 43).tobytes()


def test_calibration_and_tied_risk():
    p = np.array([[.8, .1, .1], [.8, .1, .1]])
    m, table, curve, cuts = reliability([0, 1], p, 10, [.7, .9])
    assert m["ece"] == pytest.approx(.3)
    assert m["brier"] == pytest.approx((.06+1.46)/2)
    assert m["nll"] == pytest.approx(-np.log(.08)/2)
    assert table["count"].sum() == 2
    assert len(curve) == 1 and cuts[0]["risk"] == .5 and cuts[1]["risk"] is None
    assert reliability([0], np.array([[1., 0., 0.]]), 10, [1])[1].bin.iloc[0] == 9


def test_temperature_and_group_isolation():
    for t in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            scaled([[1, 2, 3]], t)
    assert scaled([[1, 2, 3]], 2).argmax() == 2
    groups = np.repeat(np.arange(18), 2)
    seen = []
    for a, b in held_out(groups % 3, groups):
        assert not set(groups[a]) & set(groups[b])
        seen.extend(b)
    assert sorted(seen) == list(range(36))


def test_alignment():
    rows = pd.DataFrame(dict(path=["a", "b"], target=[0, 2], split="validation"))
    result = rows.assign(pred=[0, 2], p0=[.8, .1], p1=.1, p2=[.1, .8])
    assert aligned(rows, result).shape == (2, 3)
    for broken in [result.iloc[::-1], result.assign(pred=1), result.assign(p0=.3),
                   result.assign(p0=np.nan), result.assign(target=1)]:
        with pytest.raises(ValueError):
            aligned(rows, broken)


def test_isolation():
    assert folder("robustness", "champion").is_relative_to(OUT)
    for family, name in [("primary", "test"), ("calibration", "../results"), ("ablations", "X:/")]:
        with pytest.raises(ValueError):
            folder(family, name)


def test_resume_requires_success_and_intact_files(tmp_path, monkeypatch):
    spec = {"seed": 42}
    assert completed(tmp_path, spec) is None
    info = SimpleNamespace(status="FINISHED")
    monkeypatch.setattr("mlflow.get_run", lambda rid: SimpleNamespace(info=info))
    path = tmp_path/"data.csv"
    path.write_text("intact")
    write(tmp_path/"summary.json", dict(run_id="example", spec=spec, files={path.name: digest(path)}))
    assert completed(tmp_path, spec)["spec"] == spec
    with pytest.raises(ValueError):
        completed(tmp_path, {"seed": 123})
    info.status = "FAILED"
    with pytest.raises(ValueError):
        completed(tmp_path, spec)
    info.status = "FINISHED"
    path.write_text("changed")
    with pytest.raises(ValueError):
        completed(tmp_path, spec)


def test_dispersion_and_pairing():
    df = pd.DataFrame({"arm": ["a", "a"], "seed": [42, 123], "score": [1., 3.]})
    assert "score_sd" not in aggregate(df.iloc[:1], "arm")
    assert aggregate(df, "arm").score_sd.iloc[0] == pytest.approx(np.sqrt(2))
    assert differences(pd.DataFrame({"arm": ["imagenet", "random"], "seed": [42, 123]})).empty


@pytest.mark.parametrize("role", ["champion", "challenger"])
def test_every_saved_condition_against_rows(role):
    rows = read_partition("validation")
    base = OUT/"robustness"/role
    summary = read(base/"summary.json")
    frames = pd.read_csv(base/summary["run_id"]/"predictions.csv.gz", float_precision="round_trip")
    assert len(frames) == len(rows)*25
    assert summary["spec"]["reference_run_id"] == read(FREEZE)[role]
    groups = frames.groupby(["kind", "level"])
    assert len(groups) == len(summary["conditions"]) == 25
    clean = groups.get_group(("clean", 0))
    for item in summary["conditions"]:
        frame = groups.get_group((item["kind"], item["level"]))
        p = aligned(rows, frame)
        assert p.max(1).mean() == pytest.approx(item["confidence"])
        assert (clean.pred.to_numpy() != frame.pred.to_numpy()).mean() == pytest.approx(item["flip_rate"])
        for k, v in scores(rows.target, frame.pred).items():
            assert v == pytest.approx(item[k])


def test_saved_calibration_recomputed():
    cal = read(OUT/"calibration/champion/summary.json")
    src = OUT/"robustness/champion"/cal["spec"]["source_run"]/"clean.csv"
    rows = read_partition("validation")
    p = aligned(rows, pd.read_csv(src, float_precision="round_trip"))
    metrics, _, _, cuts = reliability(rows.target, p, protocol()["bins"], protocol()["thresholds"])
    assert metrics == pytest.approx(cal["metrics"])
    assert cuts == cal["thresholds"]


def test_training_rows_and_matched_budgets():
    rows = read_partition("validation")
    summaries = pd.read_csv(OUT/"summary.csv")
    for seed, block in summaries.groupby("seed"):
        assert not block.arm.duplicated().any()
        table = block.set_index("arm")
        staged = table.loc["staged", "run_id"]
        for arm, record in table.iterrows():
            if arm == "staged":
                continue
            path = OUT/"ablations"/f"{arm}-{seed}"
            item = read(path/"summary.json")
            spec = item["spec"]
            assert record.run_id == item["run_id"]
            expected = table.loc["imagenet", "run_id"] if arm == "random" else staged
            assert spec["reference_run_id"] == expected
            val = pd.read_csv(path/record.run_id/"validation.csv")
            assert val[["path", "target"]].equals(rows[["path", "target"]])
            for key, value in scores(rows.target, val.pred).items():
                assert record[key] == pytest.approx(value)
            if arm in ("imagenet", "random"):
                assert item["epochs"] == protocol()["end_to_end"]["epochs"]
                assert item["full_trainable"] == item["parameters"]
            if arm == "head":
                assert item["head_trainable"] == item["frozen_trainable"]
        assert table.loc["imagenet", "first_trainable"] == table.loc["random", "first_trainable"]
