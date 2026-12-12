from html import escape
from pathlib import Path

import streamlit as st

from . import LABELS, NAMES


def brand():
    st.html("""<div class="brand"><span>PotatoVision <b>AI</b></span></div>
    <div class="fine" style="margin:11px 0 12px">Explainable Potato Leaf Disease Intelligence</div>""")


def heading(title, subtitle, tag="Research prototype"):
    st.html(f'<div class="heading"><div><h1>{title}</h1><div class="sub">{subtitle}</div></div>'
            f'<span class="chip">{tag}</span></div>')


def note(text):
    st.html(f'<div class="note">{escape(text)}</div>')


def kicker(text):
    st.html(f'<div class="kicker">{escape(text)}</div>')


def summary(provider, result):
    bars = ""
    for i, (name, p) in enumerate(zip(LABELS, result.probabilities)):
        active = "winner" if i == result.index else ""
        bars += (f'<div class="barlabel"><span>{name}</span><b>{p:.2%}</b></div>'
                 f'<div class="track"><div class="{active}" style="width:{100*p:.5f}%"></div></div>')
    st.html(f"""<div class="result"><div><div class="fine">Predicted class</div>
    <strong>{result.label}</strong></div><div class="score"><div class="fine">Softmax confidence</div>
    <strong>{result.probabilities[result.index]:.2%}</strong></div></div>{bars}
    <div class="meta"><b>{NAMES[provider.profile]}</b> &nbsp; · &nbsp; {provider.parameters:,} parameters<br>
    {escape(provider.source)} &nbsp; · &nbsp; {provider.device.upper()} &nbsp; · &nbsp; {result.milliseconds:.1f} ms</div>""")
    if provider.notice:
        st.caption(provider.notice)


def figure(path):
    if not Path(path).is_file():
        st.warning(f"Saved figure unavailable · {Path(path).name}")
    else:
        st.image(str(path), width="stretch")
