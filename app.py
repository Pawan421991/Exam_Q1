import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="LogiTech Supply Chain Risk", layout="wide")

st.title("LogiTech Global Supply Chain Risk")
st.caption("Predict Late Delivery Risk + show clusters & anomalies (if available).")

MODEL_PATH = "logitech_late_delivery_classifier.joblib"
UNSUP_PATH = "logitech_unsupervised_models.joblib"

@st.cache_resource
def load_models():
    model = joblib.load(MODEL_PATH)
    unsup = joblib.load(UNSUP_PATH)
    return model, unsup

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Parse date columns if present
    for dc in ["Order_Date", "Delivery_Confirmation_Date"]:
        if dc in df.columns:
            df[dc] = pd.to_datetime(df[dc], errors="coerce")

    # Derived features
    if "Order_Date" in df.columns and "Delivery_Confirmation_Date" in df.columns:
        df["Actual_Transit_Days"] = (df["Delivery_Confirmation_Date"] - df["Order_Date"]).dt.days

    if "Order_Date" in df.columns:
        df["Order_DayOfWeek"] = df["Order_Date"].dt.dayofweek
        df["Order_Month"] = df["Order_Date"].dt.month

    return df

def align_features_for_model(X: pd.DataFrame) -> pd.DataFrame:
    # Must match training: drop Order_ID if present, and ensure target not included
    X = X.copy()
    if "Late_Delivery_Status" in X.columns:
        X = X.drop(columns=["Late_Delivery_Status"])
    if "Order_ID" in X.columns:
        X = X.drop(columns=["Order_ID"])
    return X

def safe_predict_proba(model, X):
    # RandomForestClassifier supports predict_proba
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        # assume positive class is label 1
        class_labels = list(model.classes_)
        if 1 in class_labels:
            idx = class_labels.index(1)
            return proba[:, idx]
    # fallback: use predict as probability-like
    return model.predict(X).astype(float)

# Sidebar instructions
st.sidebar.header("How to use")
st.sidebar.write("1) Upload your CSV (same columns as training data).")
st.sidebar.write("2) App will predict Late Delivery risk probability.")
st.sidebar.write("3) App will also assign Cluster + Anomaly flag (if unsupervised models found).")

# Load models
try:
    model, unsup = load_models()
except Exception as e:
    st.error(
        "Models not found or failed to load.\n\n"
        "Make sure these files are in the same repo folder as app.py:\n"
        "- logitech_late_delivery_classifier.joblib\n"
        "- logitech_unsupervised_models.joblib\n\n"
        f"Error: {e}"
    )
    st.stop()

uploaded = st.file_uploader("Upload supply chain CSV", type=["csv"])

if uploaded is None:
    st.info("Upload a CSV to begin.")
    st.stop()

df = pd.read_csv(uploaded)
df.columns = [c.strip().replace(" ", "_").replace("-", "_") for c in df.columns]

st.subheader("Preview")
st.dataframe(df.head(20), use_container_width=True)

# Feature engineering (dates)
df_fe = add_time_features(df)

# Build X for prediction
X = align_features_for_model(df_fe)

# Predict
try:
    risk_prob = safe_predict_proba(model, X)
    df_out = df.copy()
    df_out["Late_Delivery_Risk_Prob"] = risk_prob
    df_out["Late_Delivery_Pred"] = (risk_prob >= 0.5).astype(int)
except Exception as e:
    st.error(f"Prediction failed. Please ensure input columns match training data.\n\nError: {e}")
    st.stop()

# Unsupervised: cluster + anomaly
try:
    preprocess = unsup["preprocess"]
    kmeans = unsup["kmeans"]
    iso = unsup["isolation_forest"]

    X_uns = align_features_for_model(add_time_features(df.copy()))
    X_mat = preprocess.transform(X_uns)

    df_out["Cluster"] = kmeans.predict(X_mat)
    df_out["Anomaly_Score"] = iso.decision_function(X_mat)
    df_out["Anomaly_Flag"] = (iso.predict(X_mat) == -1).astype(int)
except Exception:
    # If anything fails, skip unsupervised outputs
    pass

st.subheader("Results")
col1, col2, col3 = st.columns(3)
col1.metric("Rows Scored", len(df_out))
col2.metric("Predicted Late (%)", f"{100*df_out['Late_Delivery_Pred'].mean():.1f}")
col3.metric("Avg Risk Prob", f"{df_out['Late_Delivery_Risk_Prob'].mean():.3f}")

# Show top risky shipments
st.markdown("### Top 20 Highest Late-Delivery Risk")
st.dataframe(df_out.sort_values("Late_Delivery_Risk_Prob", ascending=False).head(20), use_container_width=True)

# Simple aggregations (if present)
st.markdown("### Risk Breakdown")
c1, c2 = st.columns(2)

if "Route_ID" in df_out.columns:
    route_summary = df_out.groupby("Route_ID")["Late_Delivery_Risk_Prob"].agg(["count","mean"]).rename(columns={"mean":"avg_risk"}).sort_values("avg_risk", ascending=False)
    with c1:
        st.write("By Route_ID")
        st.dataframe(route_summary, use_container_width=True)

if "Transport_Mode" in df_out.columns:
    mode_summary = df_out.groupby("Transport_Mode")["Late_Delivery_Risk_Prob"].agg(["count","mean"]).rename(columns={"mean":"avg_risk"}).sort_values("avg_risk", ascending=False)
    with c2:
        st.write("By Transport_Mode")
        st.dataframe(mode_summary, use_container_width=True)

# Download scored file
st.markdown("### Download")
out_csv = df_out.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download Scored CSV",
    data=out_csv,
    file_name="logitech_scored_output.csv",
    mime="text/csv"
)
