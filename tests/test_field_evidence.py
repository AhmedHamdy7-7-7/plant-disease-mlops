"""Offline checks of the published evidence and optional local replicas."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/v2"


def test_split_and_selection():
    d = pd.read_csv(DOC/"field/split.csv")
    assert len(d) == d.sha256.nunique() == 8154
    assert d.groupby("group_id").split.nunique().max() == 1
    assert (pd.crosstab(d.label, d.split)[["train", "validation", "test"]].values ==
            [1902, 408, 408]).all()
    for row in pd.read_csv(DOC/"field/registry.csv").itertuples():
        cfg = json.loads((DOC/f"field/{row.profile}_config.json").read_text())
        assert cfg["classes"] == ["early_blight", "late_blight", "healthy"]
        assert cfg["lock_sha256"] == row.lock_sha256
        assert row.samples == 1224 and row.max_probability_error < 1e-4
        assert row.max_logit_error < 1e-4


def test_attribution_population():
    data = pd.read_csv(DOC/"cam/measurements.csv")
    samples = pd.read_csv(DOC/"cam/sample.csv")
    split = pd.read_csv(DOC/"field/split.csv")
    assert set(samples.sha256) <= set(split.query("split=='validation'").sha256)
    assert samples.group_id.nunique() == 27 and samples.label.value_counts().eq(10).all()
    assert len(data) == 360 and set(data.id) == set(samples.id)
    assert data.groupby(["method","layer"]).id.nunique().eq(30).all()
    assert not data.constant.any() and data.cpu_corr.min() > .9995
    for row in pd.read_csv(DOC/"cam/summary.csv").itertuples():
        rows = data[(data.method==row.method)&(data.layer==row.layer)]
        assert np.isclose(rows.deletion.mean(), row.deletion)
        assert np.isclose(rows.insertion.mean(), row.insertion)
        assert np.isclose(rows.gap.mean(), row.least-row.deletion)


def test_exported_run_identities():
    runs = pd.read_csv(DOC/"tracking/tracking.csv")
    all_runs = pd.read_csv(DOC/"tracking/all_runs.csv")
    assert len(runs)==runs.run_id.nunique()==27 and runs.experiment.nunique()==9
    assert all_runs.run_id.nunique()==81 and len(set(all_runs.run_id)-set(runs.run_id))==54
    assert set(runs.loc[runs.experiment.str.endswith("CAM-Comparison"),"run_id"]) == {
        "00d52490c0ba4c618c76314526b12f78"}


@pytest.mark.skipif(os.getenv("CHECK_FIELD")!="1", reason="Requires local sealed evidence")
def test_frozen_sensitivity_replay(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    import field_review as review
    monkeypatch.setattr(review, "OUT", tmp_path)
    frame = pd.read_csv(review.RELEASE/"release_manifest.csv").set_index("id")
    pairs = pd.read_csv(review.XAI/"evidence/pairs/pair_audit.csv")
    test = review.components(frame, pairs)
    assert test.excluded.sum()==29
    assert test[~test.excluded].component.nunique()==266
    # Compare each archived prediction vector on both frozen populations.
    for row in pd.read_csv(DOC/"field/sensitivity.csv").itertuples():
        if row.model.startswith("delta_"):
            continue
        ids = test.index if row.scope=="locked" else test.index[~test.excluded]
        p = pd.read_csv(review.E/(row.model+"_test")/"predictions.csv").set_index("id").loc[ids]
        cm = pd.crosstab(p.target,p.pred).values
        assert np.isclose(np.trace(cm)/len(ids),row.accuracy)
        assert np.isclose((2*np.diag(cm)/(cm.sum(0)+cm.sum(1))).mean(),row.macro_f1)


@pytest.mark.skipif(os.getenv("CHECK_FIELD")!="1", reason="Requires local MLflow and evidence")
def test_import_replay_without_writes(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    import field_mlflow as tracking
    original = tracking.client
    class ReadOnly:
        def __getattr__(self, name):
            assert name.startswith(("get_", "search_")), name
            return getattr(original,name)
    monkeypatch.setattr(tracking, "client", ReadOnly())
    output = tracking.OUT
    # Keep the source paths relative to the real evidence directory.
    monkeypatch.setattr(tracking, "save", lambda *args: None)
    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda *args, **kwargs: None)
    tracking.imports()
    assert set(tracking.logged.values())==set(pd.read_csv(output/"mlflow_runs.csv").run_id)
