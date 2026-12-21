"""Read-only views over published research outputs."""
from contextlib import contextmanager

import altair as alt
import pandas as pd
import streamlit as st

from src.data import CLASSES
from src.utils.paths import OUTPUTS
from . import LABELS, NAMES, PROFILES
from .components import heading, note, figure, kicker
from .research_data import document, table, robustness

csv = st.cache_data(show_spinner=False, ttl=120)(table)
record = st.cache_data(show_spinner=False, ttl=120)(document)
stress = st.cache_data(show_spinner=False, ttl=120)(robustness)
MODELS = {k: NAMES[v] for k, v in PROFILES.items()}
COLORS = ["#116748", "#C07734"]


@contextmanager
def section(title, key):
    with st.container(key="card_"+key):
        st.subheader(title)
        try:
            yield
        except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError, StopIteration):
            st.warning(f"{title} unavailable. Restore the original saved artifact and refresh.")


def grid(frame):
    st.dataframe(frame, hide_index=True, width="stretch")


def metrics(items):
    for col, (title, value) in zip(st.columns(len(items)), items):
        col.metric(title, value)


def percent(df, cols):
    return df.assign(**{col: df[col].map("{:.2%}".format) for col in cols})


def primary():
    with section("Champion on the locked test set", "test"):
        data = csv("results/test_per_seed.csv", ["profile", "run_id", "accuracy", "macro_f1", "balanced_accuracy"])
        selection = record("results/selection.json")
        row = data[data.run_id == selection["champion"]].iloc[0]
        metrics([("Accuracy", f"{row.accuracy:.2%}"), ("Balanced accuracy", f"{row.balanced_accuracy:.2%}"),
                 ("Macro-F1", f"{row.macro_f1:.2%}"), ("Healthy F1", f"{row.healthy_f1:.2%}")])
        st.caption(f"{NAMES[row.profile]} · Seed {row.seed} · Selected on grouped validation before final evaluation")
        with st.expander("Champion confusion matrix"):
            figure(OUTPUTS/"results"/"final"/f"{row.profile}-{row.seed}"/"confusion.png")
    with section("Architecture comparison", "architectures"):
        data = csv("results/seed_summary.csv", ["profile", "accuracy_mean", "macro_f1_mean"])
        frame = pd.DataFrame({"Architecture": data.profile.map(NAMES)})
        for label, key in [("Accuracy", "accuracy"), ("Balanced accuracy", "balanced_accuracy"),
                           ("Macro-F1", "macro_f1"), ("Healthy F1", "healthy_f1")]:
            frame[label] = [f"{m*100:.2f} ± {s*100:.2f}" for m, s in zip(data[key+"_mean"], data[key+"_std"])]
        grid(frame)
        st.caption("Grouped test scores in percent · Mean ± sample SD across training seeds")
    with section("Per-seed test metrics", "seeds"):
        data = csv("results/test_per_seed.csv", ["profile", "seed", "macro_f1"])
        cols = ["accuracy", "balanced_accuracy", "macro_f1", "healthy_f1"]
        data = percent(data, cols)
        data["profile"] = data.profile.map(NAMES)
        grid(data[["profile", "seed", *cols]].rename(columns={"profile": "Architecture", "seed": "Seed",
             "accuracy": "Accuracy", "macro_f1": "Macro-F1", "healthy_f1": "Healthy F1",
             "balanced_accuracy": "Balanced accuracy"}))
    with section("Training and validation curves", "training"):
        runs = record("results/selection.json")["runs"]
        choice = st.selectbox("Training run", [r["profile"]+"-"+str(r["seed"]) for r in runs],
                              format_func=lambda s: NAMES[s.split("-")[0]]+" · "+s.split("-")[1])
        figure(OUTPUTS/"results"/"primary"/choice/"curves.png")


def dataset():
    with section("PlantVillage potato subset", "split"):
        audit = record("metrics/audit.json")
        metrics([("Valid images", f"{audit['valid']:,}"), ("Linked pairs", audit["linked_pairs"]),
                 ("Multi-image groups", audit["non_singleton_groups"]),
                 ("Shared groups", audit["checks"]["shared_groups"])])
        counts = csv("metrics/split_distribution.csv", ["label", "train", "validation", "test"]).copy()
        counts["label"] = counts.label.map(dict(zip(CLASSES, LABELS)))
        counts["Total"] = counts[["train", "validation", "test"]].sum(axis=1)
        counts.loc[len(counts)] = ["All classes", *counts.iloc[:, 1:].sum().tolist()]
        grid(counts.rename(columns={"label": "Class", "train": "Training", "validation": "Validation",
                                    "test": "Test"}))
        st.write("The audit checked file and pixel hashes, screened perceptual hashes within eight bits "
                 "and matched local SIFT features using geometric verification. Visual review informed "
                 "the links. Connected images stayed together during stratified splitting.")
        note("Specimen IDs were unavailable. Similar images or shared backgrounds may still span groups.")


def supplementary():
    note("Post-primary exploratory analysis · Validation only. The primary test results and model aliases remain fixed.")
    with section("Training ablations", "ablate"):
        df = csv("supplementary/contrasts.csv", ["comparison", "n", "macro_f1_pp_mean", "macro_f1_pp_sd"])
        labels = {"A": "ImageNet − random", "B": "Weighted − unit weights",
                  "C": "Augmented − no augmentation", "D": "Partial fine-tuning − head only"}
        grid(pd.DataFrame({"Paired contrast": df.comparison.map(labels), "Seeds": df.n,
                           "Macro-F1 change (pp)": df.macro_f1_pp_mean.map("{:+.2f}".format),
                           "Sample SD (pp)": df.macro_f1_pp_sd.map("{:.2f}".format)}))
        st.caption("Percentage points · Initialization used eight full-network epochs. Other comparisons "
                   "used matched staged references. Small changes near the validation ceiling are inconclusive.")
        with st.expander("See learning trajectories"):
            figure(OUTPUTS/"supplementary/figures/convergence.png")
    with section("Champion calibration", "cal"):
        data = record("supplementary/calibration/champion/summary.json")
        m = data["metrics"]
        metrics([("ECE", f"{m['ece']:.5f}"), ("Brier score", f"{m['brier']:.5f}"),
                 ("NLL", f"{m['nll']:.5f}"), ("Mean confidence", f"{m['confidence']:.2%}")])
        st.caption(f"Clean validation errors · {m['errors']}. No temperature was fitted. "
                   "These results cannot validate a confidence threshold for field use.")
        figure(OUTPUTS/"supplementary/calibration/champion"/data["run_id"]/"reliability.png")
    with section("Synthetic perturbations", "rob"):
        figure(OUTPUTS/"supplementary/figures/heatmap.png")
        st.caption("Open Robustness to compare measured scores by severity and class.")


def tracking():
    with section("Registry snapshot", "registry"):
        reg = csv("mlflow_evidence/registry.csv", ["alias", "version", "primary_run_id", "profile"])
        grid(pd.DataFrame({"Alias": reg.alias, "Version": reg.version, "Model": reg.profile.map(NAMES),
                           "Seed": reg.seed, "Primary run": reg.primary_run_id}))
        st.caption("Saved at promotion. The inference panel shows the source actually used in this session.")
    with section("MLflow experiments", "experiments"):
        runs = pd.concat([csv(p, ["experiment", "status", "run_id"]) for p in
                          ("mlflow_evidence/runs.csv", "supplementary/evidence/index.csv")])
        grid(runs.drop_duplicates("run_id").groupby(["experiment", "status"]).size().reset_index(name="Runs"))
        st.caption("Exported records include benchmarks, evaluation and registry activity as well as training.")


def research():
    heading("Research overview", "Explore the saved study results and experimental design.", "Saved artifacts")
    sections = {"Primary test": primary, "Dataset": dataset, "Supplementary": supplementary, "MLflow": tracking}
    key = st.segmented_control("Study section", list(sections), required=True, default="Primary test",
                               label_visibility="collapsed")
    sections[key]()


def robustness_page():
    heading("Robustness", "How the frozen models respond to controlled changes in image quality.", "Validation only")
    with section("Synthetic stress tests", "stress"):
        df = stress()
        means = df[df.level > 0].groupby("role").macro_f1.mean()
        metrics([(name+" · mean F1", f"{means[role]:.2%}") for role, name in MODELS.items()])
        winner = MODELS[means.idxmax()]
        st.caption(f"{winner} scored higher on average across the 24 equally weighted perturbations. "
                   "EfficientNetV2-B0 remains the original champion. These synthetic views cannot establish field accuracy.")
        kinds = df[df.level > 0].kind.unique().tolist()
        names = dict(blur="Gaussian blur", resolution="Resolution degradation", dark="Reduced brightness",
                     bright="Increased brightness", contrast="Reduced contrast", jpeg="JPEG compression",
                     rotation="Rotation", noise="Gaussian noise")
        kind = st.selectbox("Perturbation", kinds, index=kinds.index("blur"), format_func=names.get)
        subset = df[df.kind.isin(["clean", kind])].copy()
        subset["role"] = subset.role.map(MODELS)
        levels = ["Clean", "Mild", "Moderate", "Severe"]
        subset["level"] = subset.level.map(dict(enumerate(levels)))
        lower = max(0, int(subset.macro_f1.min()*20-1)/20)
        graph = alt.Chart(subset).mark_line(point=alt.OverlayMarkDef(filled=True, size=75), strokeWidth=3).encode(
            x=alt.X("level:N", sort=levels, title=None, axis=alt.Axis(labelAngle=0, labelPadding=9)),
            y=alt.Y("macro_f1:Q", title="Macro-F1", axis=alt.Axis(format=".0%", tickCount=6),
                    scale=alt.Scale(domain=[lower, 1.005], zero=False, nice=False)),
            color=alt.Color("role:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=list(MODELS.values()), range=COLORS)),
            tooltip=[alt.Tooltip("role:N", title="Model"), alt.Tooltip("level:N", title="Severity"),
                     alt.Tooltip("macro_f1:Q", title="Macro-F1", format=".2%")]
        ).properties(height=215, background="white")
        st.altair_chart(graph, width="stretch")
        cols = ["macro_f1", "balanced_accuracy", "early_recall", "late_recall", "healthy_recall", "flip_rate"]
        view = percent(subset, cols)[["role", "level", "value", *cols]]
        view.columns = ["Model", "Level", "Setting", "F1", "Bal. acc.", "Early R", "Late R", "Healthy R", "Flips"]
        grid(view)
        st.caption("F1 is macro-averaged. R denotes class recall. Flips compare each model with its own clean predictions.")
    with section("Severe image degradation", "severe"):
        df = stress()
        for kind, title in [("blur", "Gaussian blur"), ("resolution", "Resolution bottleneck")]:
            severe = df[(df.kind == kind) & (df.level == 3)].set_index("role")
            st.markdown(f"**{title} · {severe.value.iloc[0]:g} px**")
            st.write("  /  ".join(f"{name} · {severe.loc[role, 'macro_f1']:.2%} macro-F1, "
                                  f"{severe.loc[role, 'late_recall']:.2%} late-blight recall"
                                  for role, name in MODELS.items()))
        figure(OUTPUTS/"supplementary/figures/severe.png")


def about():
    heading("About PotatoVision AI", "Explainable Potato Leaf Disease Intelligence")
    with section("V2 field study", "field_intro"):
        st.write("Ahmed Hamdy · Field revision. MobileNetV2 is the default demonstration model. "
                 "Related photographs may cross partitions. The exploratory exclusions cannot correct "
                 "possible training and validation overlap. Independent field evaluation remains necessary.")
    with section("New Giza University · Original V1 study", "people"):
        st.markdown("**Leakage-Aware Evaluation and Explainability of Transfer-Learning CNNs for "
                    "Potato Leaf Disease Classification Using PlantVillage**")
        st.write("Ahmed Hamdy — 202302093  ·  Yasin Abdallah — 202302084")
        kicker("Research objective")
        st.write("Compare a custom CNN with two transfer-learning classifiers, reduce near-duplicate "
                 "leakage and investigate which image regions influence predictions. The team grouped "
                 "similar images before splitting, selected models on validation and evaluated the frozen "
                 "representatives separately.")
        kicker("Technology")
        st.write("Streamlit · PyTorch · torchvision · timm · Pillow · MLflow · Grad-CAM")
        st.link_button("View GitHub repository", "https://github.com/AhmedHamdy7-7-7/plant-disease-mlops")
    with section("Limits of use", "limits"):
        st.write("This academic prototype supports only potato early blight, late blight and healthy leaves. "
                 "It cannot reject unrelated species or other diseases. Controlled PlantVillage backgrounds "
                 "differ from farm scenes. High benchmark scores do not guarantee field accuracy. Blur, low "
                 "resolution and lighting can alter results. Softmax scores are relative model outputs. "
                 "Grad-CAM does not establish causal reasoning or confirm a lesion.")
        note("Do not use this prototype to make treatment decisions.")
