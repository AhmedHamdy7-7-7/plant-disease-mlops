"""Local review only. Run with Streamlit bound to 127.0.0.1."""
import hashlib
import io
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1] / "outputs/v2"
RELEASE = ROOT / "field_8286529_final_seed42"
REVIEW = ROOT / "stage7_review"
OPTIONS = ["Leave pending", "Confirmed duplicate", "Likely related views",
           "Possible related views", "Distinct images", "Inconclusive"]


def connect(folder):
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / "decisions.sqlite")
    db.execute("""CREATE TABLE IF NOT EXISTS decisions(
        event INTEGER PRIMARY KEY, pair TEXT, reviewer TEXT, human_decision TEXT,
        notes TEXT, confirmed_utc TEXT, query_sha256 TEXT, reference_sha256 TEXT)""")
    return db


def save(db, row, choice, notes):
    if choice not in OPTIONS:
        raise ValueError("Unknown decision")
    pending = choice == OPTIONS[0]
    with db:
        db.execute("INSERT INTO decisions VALUES(NULL,?,?,?,?,?,?,?)", (
            row.pair, "" if pending else "Ahmed Hamdy", "" if pending else choice,
            notes.strip(), datetime.now(timezone.utc).isoformat(),
            row.query_sha256, row.reference_sha256))


def current(db, rows):
    history = pd.read_sql("SELECT * FROM decisions ORDER BY event", db)
    latest = history.drop_duplicates("pair", keep="last")
    return rows.merge(latest, how="left", on=["pair","query_sha256","reference_sha256"],
                      validate="one_to_one").fillna("")


def original(frame, row, side):
    entry = frame.loc[int(row[side+"_id"])]
    assert entry.split == row[side+"_split"] and entry.archive_file == entry.split+".zip"
    with ZipFile(RELEASE / entry.archive_file) as archive:
        data = archive.read(entry.path)
    if hashlib.sha256(data).hexdigest() != entry.sha256 or entry.sha256 != row[side+"_sha256"]:
        raise ValueError("Image identity mismatch")
    return data


def main():
    st.set_page_config(page_title="PotatoVision · Pair review", layout="wide")
    rows = pd.read_csv(ROOT / "stage6/proposals.csv", keep_default_na=False)
    assert rows.pair.tolist() == [f"P{i:02}" for i in range(1,27)]
    frame = pd.read_csv(RELEASE / "release_manifest.csv").set_index("id")
    db = connect(REVIEW)
    data = current(db, rows)
    done = int(data.human_decision.ne("").sum())
    st.title("Cross-partition photograph review")
    st.progress(done / len(data), text=f"{done} of 26 decisions recorded · {26-done} pending")
    st.caption("AI suggestions are provisional. Only the confirmation button records a decision. "
               "Inconclusive means reviewed but unresolved. No changes to the dataset or scores.")
    labels = {r.pair:f"{r.pair} · {r.human_decision or 'Pending'}" for r in data.itertuples()}
    def move(step):
        st.session_state.pair = data.pair.iloc[(data.pair.tolist().index(st.session_state.pair)+step)%26]
    nav = st.columns([1,3,1], vertical_alignment="bottom")
    nav[0].button("Previous", on_click=move, args=(-1,))
    pair = nav[1].selectbox("Pair", list(labels), format_func=labels.get, key="pair")
    nav[2].button("Next", on_click=move, args=(1,))
    row = data[data.pair==pair].iloc[0]
    st.subheader(f"{pair} · {row.label.replace('_',' ').title()} · {row.human_decision or 'Pending'}")
    zoom = st.toggle("Inspect at original pixel size")
    for col,side in zip(st.columns(2),["query","reference"]):
        with col:
            raw = original(frame, row, side)
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
            st.markdown(f"**{row[side+'_split'].title()} · Image {row[side+'_id']}**")
            st.caption(f"{row[side+'_exif_time'] or 'No capture timestamp'} · {image.width} × {image.height} · Group {row[side+'_group_id']}")
            if zoom:
                import base64
                b64 = base64.b64encode(raw).decode()
                st.html(f'<div style="overflow:auto;height:520px"><img style="max-width:none;width:auto" src="data:image/jpeg;base64,{b64}"></div>')
            else:
                st.image(image, width="stretch")
            st.download_button("Open original file", raw, f"{pair}-{side}.jpg", "image/jpeg", key=pair+side)
    st.write(f"**AI proposal** · {row.proposal}  —  {row.AI_visual_note}")
    st.write(f"SIFT inliers {row.sift_inliers}/{row.sift_matches} · ORB inliers {row.inliers}/{row.orb_matches} · "
             f"pHash distance {row.phash_distance} · Capture interval {row.seconds_apart} s · Exact duplicate {row.exact_duplicate}")
    with st.form("decision_"+pair):
        choice = st.radio("Your classification", OPTIONS, index=OPTIONS.index(row.human_decision or OPTIONS[0]), horizontal=True)
        notes = st.text_input("Rationale or uncertainty", value=row.notes)
        st.caption("To accept a suggestion, select its matching category. For ‘possibly distinct’, choose your own conclusion. "
                   "Confirming Leave pending clears the active decision and keeps its audit trail.")
        if st.form_submit_button("Confirm and save this pair", type="primary"):
            save(db,row,choice,notes)
            db.close()
            st.rerun()
    db.close()
    fields = ["pair","proposal","AI_visual_note","reviewer","human_decision","notes","confirmed_utc"]
    st.download_button("Export current decisions", data[fields].to_csv(index=False), "human_review_stage7.csv","text/csv")


if __name__ == "__main__":
    main()
