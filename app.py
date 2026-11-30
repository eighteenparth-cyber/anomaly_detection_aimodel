"""Interactive Streamlit application for the anomaly detection model."""
from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from src.anomaly_model import fit_model, evaluate_holdout

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data" / "sample_network_activity.csv"

st.set_page_config(page_title="Anomaly Detection AI", page_icon="🔎", layout="wide")
st.title("🔎 AI-Based Network Anomaly Detection")
st.write("Train an unsupervised Isolation Forest model to flag unusual records in numeric data.")

with st.sidebar:
    st.header("Model configuration")
    contamination = st.slider("Expected anomaly proportion", 0.01, 0.30, 0.10, 0.01)
    st.caption("This is an estimate that affects how many records the model flags. It is not a measured probability.")

uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
use_sample = st.checkbox("Use the included sample dataset", value=True)
data = None
if uploaded is not None:
    try:
        data = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
elif use_sample:
    data = pd.read_csv(SAMPLE)

if data is not None:
    st.subheader("1. Data preview")
    st.caption(f"{len(data):,} rows · {len(data.columns)} columns")
    st.dataframe(data.head(10), use_container_width=True)

    left, right = st.columns(2)
    with left:
        if st.button("Train model and detect anomalies", type="primary", use_container_width=True):
            try:
                model, results, features = fit_model(data, contamination)
                st.session_state["results"] = results
                st.session_state["features"] = features
                st.session_state["model"] = model
                st.session_state.pop("metrics", None)
            except Exception as exc:
                st.error(str(exc))
    with right:
        if st.button("Evaluate with labelled test split", use_container_width=True):
            try:
                _, metrics, _ = evaluate_holdout(data, contamination)
                st.session_state["metrics"] = metrics
            except Exception as exc:
                st.warning(str(exc))

if "results" in st.session_state:
    results = st.session_state["results"]
    anomalies = int((results["prediction"] == "Anomaly").sum())
    a, b, c = st.columns(3)
    a.metric("Records analysed", f"{len(results):,}")
    b.metric("Flagged anomalies", f"{anomalies:,}")
    c.metric("Normal records", f"{len(results)-anomalies:,}")

    st.subheader("2. Detection chart")
    counts = results["prediction"].value_counts().reindex(["Normal", "Anomaly"], fill_value=0)
    fig, ax = plt.subplots()
    counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Number of records")
    ax.set_title("Normal records vs flagged anomalies")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("3. Prediction results")
    show_only = st.checkbox("Show anomalies only", value=True)
    view = results[results["prediction"] == "Anomaly"] if show_only else results
    st.dataframe(view.sort_values("anomaly_score", ascending=False), use_container_width=True)
    st.download_button("Download predictions CSV", results.to_csv(index=False).encode("utf-8"),
                       "anomaly_predictions.csv", "text/csv")

if "metrics" in st.session_state:
    m = st.session_state["metrics"]
    st.subheader("4. Held-out evaluation")
    p, r, f = st.columns(3)
    p.metric("Precision", f"{m['precision']:.3f}")
    r.metric("Recall", f"{m['recall']:.3f}")
    f.metric("F1-score", f"{m['f1_score']:.3f}")
    st.write("Confusion matrix (rows = actual [normal, anomaly]; columns = predicted [normal, anomaly]):")
    st.dataframe(pd.DataFrame(m["confusion_matrix"],
                              index=["Actual normal", "Actual anomaly"],
                              columns=["Predicted normal", "Predicted anomaly"]))
    st.caption("These metrics are meaningful only when the uploaded data has a trustworthy 0/1 ground-truth label.")

st.divider()
st.caption("A flagged anomaly is an unusual record, not proof of an attack. Review alerts before taking action.")
