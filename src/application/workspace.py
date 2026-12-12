"""Session-local image selection with shared, synchronized read-only models."""
import streamlit as st
import torch

from src.data import RAW
from src.data.split import read_partition
from src.experiments.common import protocol
from src.experiments.inference import perturb
from src.models import TARGET
from . import LABELS, NAMES, PROFILES
from .components import heading, kicker, note, summary
from .explanations import gradcam, panels
from .image_validation import decode
from .inference import agree, predict
from .model_provider import ModelUnavailable, provide


@st.cache_resource(show_spinner=False, ttl=600)
def provider(role, device, mode):
    return provide(role, device, mode)


@st.cache_data(show_spinner=False)
def samples():
    try:
        rows = read_partition("validation")
        choices = rows.groupby("target", sort=True).first()
        return {f"Validation sample {i+1:02}": str(path)
                for i, path in enumerate(choices.path) if (RAW/path).is_file()}
    except (OSError, ValueError, KeyError):
        return {}


def remember_source():
    st.session_state.selected = st.session_state.source_menu


def choose(compare):
    choices = samples()
    error_message = None
    if "upload" in st.session_state:
        choices = {"Uploaded image": None, **choices}
    select, upload, model = st.columns([1.1, .76, 1.35], vertical_alignment="bottom")
    with upload:
        with st.popover("Upload image", icon=":material/upload:", width="stretch"):
            file = st.file_uploader("JPG or PNG · up to 10 MiB", type=["jpg", "jpeg", "png"],
                                    max_upload_size=10, key=f"leaf_file_{st.session_state.get('generation', 0)}")
            if file is not None and file.file_id != st.session_state.get("last_id"):
                try:
                    image = decode(file.getvalue(), file.name)
                except ValueError as error:
                    error_message = str(error)
                    st.error(error_message)
                else:
                    st.session_state.update(upload=image, last_id=file.file_id, selected="Uploaded image")
                    st.rerun()
            if "upload" in st.session_state and st.button("Forget uploaded image"):
                st.session_state.generation = st.session_state.get("generation", 0)+1
                for key in ("upload", "last_id", "selected"):
                    st.session_state.pop(key, None)
                st.rerun()
    with select:
        if not choices:
            if error_message:
                st.warning(error_message)
            st.info("Upload a potato leaf image to start.")
            st.stop()
        if st.session_state.get("selected") not in choices:
            st.session_state.selected = next(iter(choices))
        st.session_state.source_menu = st.session_state.selected
        source = st.selectbox("Image source", list(choices), key="source_menu", on_change=remember_source)
    with model:
        if compare:
            st.caption("Models")
            st.markdown("**EfficientNetV2-B0**  +  **MobileNetV2**")
            roles = list(PROFILES)
        else:
            role = st.selectbox("Classification model", list(PROFILES), key="role",
                                format_func=lambda r: f"{r.title()} · {NAMES[PROFILES[r]]}")
            roles = [role]
    if error_message:
        st.warning("Upload rejected. Showing the previously selected image. "+error_message)
    path = choices[source]
    try:
        return (decode((RAW/path).read_bytes(), path) if path else st.session_state.upload), roles
    except (OSError, ValueError):
        st.error("Sample unavailable. Upload a new image or restore the validation files.")
        st.stop()


def run_models(image, roles):
    outputs = []
    for role in roles:
        try:
            with st.spinner(f"Running {NAMES[PROFILES[role]]}…"):
                model = provider(role, st.session_state.device, st.session_state.mode)
                outputs.append((model, predict(image, model)))
        except ModelUnavailable as err:
            st.error(str(err))
            st.stop()
        except (RuntimeError, ValueError):
            st.error("Inference failed. Check the selected device and model files, or switch to CPU.")
            st.stop()
    return outputs


def explanation(image, model, prediction, target, alpha):
    index = prediction.index if target == "Predicted class" else LABELS.index(target)
    try:
        cam = gradcam(image, model, index)
        views = panels(image, model.profile, cam, alpha)
    except (ValueError, RuntimeError):
        st.warning("No usable positive Grad-CAM map for this target. Try another class or image.")
        return
    for col, view, title in zip(st.columns(3), views, ("Model input", "Grad-CAM", "Overlay")):
        with col:
            st.html(f'<div class="caption">{title}</div>')
            st.image(view, width="stretch", output_format="PNG")
    st.caption(f"Target · {LABELS[index]}   /   Layer · {TARGET[model.profile]}   /   224 × 224 pixels")


def analyze(compare=False):
    if compare:
        heading("Compare models", "Inspect the same image with both frozen classifiers.")
    else:
        heading("Leaf analysis", "Identify a potato leaf class and explore the regions behind the prediction.")
    image, roles = choose(compare)
    outputs = run_models(image, roles)
    if compare:
        same = agree(outputs[0][1], outputs[1][1])
        note(("Models agree on " + outputs[0][1].label + "." if same else "Models disagree.") +
             " Comparing predictions cannot establish correctness. Confidence is model-specific.")
        for col, (model, result) in zip(st.columns(2), outputs):
            with col, st.container(key="card_"+model.role):
                kicker(model.role)
                summary(model, result)
    else:
        with st.container(key="card_analysis"):
            left, right = st.columns([1, 1.65], gap="large", vertical_alignment="center")
            with left:
                st.image(image, width="stretch", alt="Selected leaf in original proportions")
            with right:
                summary(*outputs[0])
        note("Research use only. The model always chooses early blight, late blight or healthy, even for "
             "unrelated images. Softmax confidence does not guarantee correctness.")
    with st.container(key="card_gradcam"):
        title, target_col, opacity = st.columns([1.1, 1, 1], vertical_alignment="center")
        title.subheader("Visual explanation")
        target = target_col.selectbox("Explain class", ["Predicted class", *LABELS])
        alpha = opacity.slider("Overlay opacity", 0, 100, 50, format="%d%%")/100
        for col, (model, result) in zip(st.columns(len(outputs)), outputs):
            with col:
                if compare:
                    kicker(NAMES[model.profile])
                explanation(image, model, result, target, alpha)
        st.caption("Brighter areas contributed more positive evidence to this class. Grad-CAM cannot "
                   "establish causation or confirm lesion locations. Latency measures the forward pass only.")
    if not compare:
        demonstration(image, outputs[0][0])


def demonstration(image, model):
    with st.expander("Try a synthetic image change", icon=":material/tune:"):
        try:
            plan = protocol()
        except (OSError, KeyError, ValueError):
            st.warning("Perturbation settings unavailable.")
            return
        kind = st.selectbox("Transformation", list(plan["levels"]), index=3, format_func=str.title)
        level = st.radio("Severity", ["Mild", "Moderate", "Severe"], horizontal=True, index=1)
        if st.button("Run transformed image", type="primary"):
            value = plan["levels"][kind][["Mild", "Moderate", "Severe"].index(level)]
            modified = perturb(image, kind, value, plan["noise_seed"])
            a, b = st.columns([1, 2])
            a.image(modified, width="stretch", caption=f"{kind.title()} · {value}")
            with b:
                summary(model, predict(modified, model))
            st.caption("Live example on this image only. Saved robustness measurements remain unchanged.")
