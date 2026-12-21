"""Start with python -m streamlit run app.py from the repository root."""
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "8")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import streamlit as st
import torch

st.set_page_config(page_title="PotatoVision AI", page_icon=":material/eco:", layout="wide",
                   initial_sidebar_state="auto")

from src.application.components import brand, kicker, note
from src.application.workspace import analyze
from src.application.dashboard import research, robustness_page, about

torch.set_num_threads(2)
st.html(Path(__file__).parent / "src/application/style.css")
from src.application.field_dashboard import field_page

pages = [
    st.Page(analyze, title="Leaf analysis", icon=":material/center_focus_strong:", default=True),
    st.Page(lambda: analyze(True), title="Compare models", url_path="compare", icon=":material/compare:"),
    st.Page(field_page, title="V2 field study", url_path="field", icon=":material/eco:"),
    st.Page(research, title="V1 research", url_path="research", icon=":material/bar_chart:"),
    st.Page(robustness_page, title="V1 robustness", url_path="robustness", icon=":material/tune:"),
    st.Page(about, title="About", url_path="about", icon=":material/info:"),
]
nav = st.navigation(pages, position="hidden")
with st.sidebar:
    brand()
    kicker("Workspace")
    for page in pages:
        st.page_link(page, width="stretch")
    st.divider()
    kicker("Inference settings")
    st.selectbox("Device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
                 format_func=str.upper, key="device")
    st.selectbox("Model source", ["auto", "registry", "checkpoint"], key="mode",
                 format_func={"auto": "Automatic", "registry": "MLflow registry",
                              "checkpoint": "Local checkpoint"}.get)
    st.caption("Automatic checks MLflow first, then the verified checkpoint.")
    st.divider()
    st.markdown("**New Giza University**")
    st.caption("Research demo only · Related views under review. No independent V2 field validation.")
nav.run()
