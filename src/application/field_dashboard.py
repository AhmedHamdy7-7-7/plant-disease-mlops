"""Read-only Stage 6 field evidence."""
import pandas as pd
import streamlit as st
from src.utils.paths import ROOT
from .model_provider import FIELD, FINAL
from .components import heading


def field_page():
    heading("Field study", "PotatoVision V2 · Zenodo 8286529 · frozen seed 42")
    st.warning("26 suspected cross-split pairs await human review. Related views may inflate scores. "
               "Specimen independence is unverified. No independent external evaluation.")
    out = FIELD / "stage6"
    e = FINAL / "evidence"
    xai = FIELD / "results/xai/20261221T031414_113066Z/evidence"
    try:
        scores = pd.read_csv(out / "sensitivity.csv")
        gains = scores.pop("model")
        scores.index = gains
        changes = scores.loc[gains.str.startswith("delta_").values]
        scores = scores.drop(changes.index)
        main, secondary, data, stress, cams, provenance = st.tabs(
            ["Locked test", "Sensitivity", "Data & training", "Robustness", "Grad-CAM", "Registry"])
        with main:
            st.subheader("Original field test · 1,224 images")
            st.caption("408 per class. Model selection used validation macro-F1 only.")
            table = scores.query("scope == 'locked'")
            st.dataframe(table.drop(columns=["scope", "n"]).round(5))
            chart = table.macro_f1.copy()
            chart.index = chart.index.str.split("_", expand=True)
            st.bar_chart(chart.unstack(0), stack=False, y_label="Macro-F1")
            with st.expander("Paired V2 gains in percentage points"):
                st.dataframe((changes.query("scope == 'locked'").drop(columns=["scope","n"])*100).round(3))
            st.subheader("Calibration · locked test")
            metrics = pd.read_csv(e / "all_metrics.csv").set_index("model_partition")
            st.dataframe(metrics.loc[metrics.index.str.endswith("_test"), ["ece","brier","nll","mean_confidence"]])
        with secondary:
            st.subheader("Exploratory post-hoc analysis · 1,195 images")
            st.write("Joining all flagged pairs to prior groups removes 29 healthy test images in eight "
                     "connected components touching development. 266 groups remain. This check cannot "
                     "rule out other leakage or replace the original test.")
            st.dataframe(scores.query("scope == 'sensitivity'").drop(columns="scope").round(5))
            st.caption("Paired V2 gains in percentage points")
            st.dataframe((changes.query("scope == 'sensitivity'").drop(columns=["scope","n"])*100).round(3))
            st.download_button("Group bootstrap intervals", (out / "bootstrap.csv").read_bytes(), "bootstrap.csv")
        with data:
            st.subheader("Images by class and partition")
            v1 = pd.read_csv(ROOT / "outputs/metrics/split_distribution.csv").set_index("label")
            st.write("V1 · PlantVillage")
            st.dataframe(v1)
            st.write("V2 · Field")
            st.dataframe(pd.DataFrame([[1902,408,408]]*3, index=["Early blight","Late blight","Healthy"], columns=v1.columns))
            st.image(str(e / "learning_curves.png"), width="stretch")
        with stress:
            st.subheader("Validation perturbations")
            st.image(str(e / "validation_stress.png"), width="stretch")
            st.dataframe(pd.read_csv(e / "validation_stress.csv"), hide_index=True)
        with cams:
            st.subheader("MobileNetV2 · aggregate locked test maps")
            st.image(str(xai / "test_cam/global.png"), width="stretch")
            st.caption("Activation patterns cannot establish lesion localization or causal reasoning.")
            st.dataframe(pd.read_csv(xai / "test_cam/global.csv"), hide_index=True)
        with provenance:
            st.subheader("PotatoDiseaseClassifier · verified registration snapshot")
            for row in pd.read_csv(out / "registry.csv").to_dict("records"):
                st.markdown(f"**{row['architecture']}** · @{row['alias']} · version {row['version']} · epoch {row['epoch']}")
                st.json(row, expanded=False)
            st.caption("One region and one seed. Research demonstration only.")
    except (FileNotFoundError, OSError) as exc:
        st.warning(f"Restore local field evidence to display this section. Missing file: {exc.filename}")
