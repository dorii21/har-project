import time

import numpy as np
import pandas as pd
import streamlit as st

from har.data import CODE_TO_CLASS, DATA_DIR, load_trial, split_subjects
from har.evaluate import load_model
from har.predict import classify

HZ = 50


@st.cache_resource
def get_model():
    return load_model("runs/final.pt")


st.title("Human Activity Recognition from Sensor Data")
model, ckpt = get_model()
classes = ckpt["classes"]
step = ckpt["args"]["window"] // 2

source = st.sidebar.radio("Data Source", ["Test Subject", "Custom CSV"])
if source == "Test Subject":
    test_ids = sorted(split_subjects(range(1, 25))[2])
    subject = st.sidebar.selectbox("Person", test_ids)
    paths = sorted(DATA_DIR.glob(f"*/sub_{subject}.csv"))
    file = st.sidebar.selectbox("Recording", paths, format_func=lambda p: p.parent.name)
else:
    file = st.sidebar.file_uploader("MotionSense-formatted CSV", type="csv")
smooth = st.sidebar.slider("Smoothing (Window)", 1, 9, 3)

if file is None:
    st.info("Choose or upload a recording")
    st.stop()

try:
    signal = load_trial(file)
    if source == "Custom CSV":
        file.seek(0)
    probs = classify(file, model, ckpt)
except (KeyError, ValueError) as err:
    st.error(f"File cannot be processed: {err}")
    st.stop()

table = pd.DataFrame(probs, columns=classes)
table = table.rolling(smooth, min_periods=1).mean()
table.index = np.arange(len(table)) * step / HZ
pred = table.idxmax(axis=1)
share = pred.value_counts(normalize=True)

left, right = st.columns(2)
left.metric("Most Frequent Activity", share.index[0])
right.metric("Time spent", f"{share.iloc[0]:.0%}")
if source == "Test Subject":
    truth = classes[CODE_TO_CLASS[file.parent.name.split("_")[0]]]
    st.write(
        f"Actual: **{truth}**, correctly classified windows: {(pred==truth).mean():.0%}"
    )

st.subheader("Acceleration (g)")
acc = pd.DataFrame(signal[:, :3], columns=["x", "y", "z"])
acc.index = acc.index / HZ
st.line_chart(acc)
st.subheader("Probabilities Over Time")
st.line_chart(table)
st.subheader("Activity Distribution")
st.bar_chart(share)

if st.button("Play"):
    bar = st.empty()
    for t, row in table.iterrows():
        bar.progress(
            min(float(row.max()), 1.0),
            text=f"{t:.1f} s: {row.idxmax()} ({row.max():.0%})",
        )
        time.sleep(0.2)

csv = table.assign(predicted=pred).to_csv(index_label="time_s")
st.download_button("Download Results", csv, "result.csv", "text/csv")
