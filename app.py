import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, REPORTS_DIR
from src.data_loader import clean_dataset, save_processed_dataset
from src.evaluate import load_evaluation_report
from src.predict import list_available_models, predict_dataframe
from src.train import train_models
from src.visualization import save_feature_importance


st.set_page_config(
    page_title="Advanced NIDS",
    page_icon=":shield:",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #071426; color: #E7F2FF; }
    [data-testid="stSidebar"] { background: #0B1F36; }
    .metric-card { background: #102B46; border: 1px solid #1A4C75;
                   border-radius: 12px; padding: 16px; }
    h1, h2, h3 { color: #66D9EF; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("Advanced NIDS")
section = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Dataset Management", "Model Training", "Model Evaluation",
     "Intrusion Detection", "Explainability", "About"],
)


def load_processed_data() -> pd.DataFrame | None:
    path = DATA_PROCESSED_DIR / "processed_nids.csv"
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


data = load_processed_data()
metrics = load_evaluation_report()
models = list_available_models()

if section == "Dashboard":
    st.title("Advanced AI-Powered Network Intrusion Detection")
    st.caption("Offline CSV-based network flow analyzer")
    cards = st.columns(4)
    card_values = [
        ("Analyzed flows", f"{len(data):,}" if data is not None else "No dataset"),
        ("Available models", str(len(models))),
        ("Benign %", f"{(data['label'].eq('Benign').mean()*100):.2f}%" if data is not None and "label" in data else "N/A"),
        ("Attack %", f"{(data['label'].ne('Benign').mean()*100):.2f}%" if data is not None and "label" in data else "N/A"),
    ]
    for column, (label, value) in zip(cards, card_values):
        column.markdown(f'<div class="metric-card"><b>{label}</b><h2>{value}</h2></div>', unsafe_allow_html=True)
    if not data is None:
        target = next((name for name in ("label", "attack", "class", "category", "target") if name in data), None)
        if target:
            st.subheader("Dataset Status")
            st.bar_chart(data[target].value_counts())
    if metrics:
        st.subheader("Latest Evaluation")
        best = max(metrics.items(), key=lambda item: item[1]["accuracy"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Selected Model", best[0])
        c2.metric("Accuracy", f"{best[1]['accuracy']:.4f}")
        c3.metric("Macro F1", f"{best[1]['f1_macro']:.4f}")
    else:
        st.info("No evaluation metrics are available. Place CICIDS2017 CSV files in data/raw and train a model.")

elif section == "Dataset Management":
    st.title("Dataset Management")
    uploaded = st.file_uploader("Upload a CICIDS2017-style CSV", type=["csv"])
    if uploaded:
        try:
            uploaded_frame = pd.read_csv(uploaded)
            cleaned, report = clean_dataset(uploaded_frame)
            st.success("CSV loaded and validated.")
            st.write(f"{report['rows']:,} rows, {report['columns']:,} columns")
            st.write("Missing values:", report["missing_values"])
            if report["unmapped_original_labels"]:
                st.warning("Unmapped labels: " + ", ".join(report["unmapped_original_labels"][:20]))
            target = report["target_column"]
            st.dataframe(cleaned.head(100), use_container_width=True)
            if target:
                st.subheader("Class Distribution")
                st.bar_chart(cleaned[target].value_counts())
            if st.button("Save as processed dataset"):
                save_processed_dataset(cleaned)
                st.success("Dataset saved to data/processed/processed_nids.csv")
        except Exception as exc:
            st.error(f"Could not validate the uploaded CSV: {exc}")
    elif data is not None:
        st.dataframe(data.head(100), use_container_width=True)
    else:
        st.warning("No processed dataset is available. Expected CSV files in data/raw.")

elif section == "Model Training":
    st.title("Model Training")
    algorithm = st.multiselect(
        "Algorithms",
        ["Random Forest", "XGBoost", "AdaBoost", "Voting", "Stacking"],
        default=["Random Forest", "AdaBoost"],
    )
    max_features = st.slider("Maximum selected features", 10, 80, 40)
    if st.button("Start Training", disabled=data is None):
        try:
            target = next((name for name in ("label", "attack", "class", "category", "target") if name in data), None)
            if target is None:
                st.error("No label column was detected.")
            else:
                with st.spinner("Training models..."):
                    training = train_models(
                        data,
                        target,
                        selected_models=algorithm,
                        max_features=max_features,
                    )
                st.success("Training completed and models saved.")
                for name, timing in training["training"].items():
                    st.write(f"{name}: {timing['training_seconds']} seconds")
        except Exception as exc:
            st.error(f"Training failed: {exc}")
    if data is None:
        st.info("A dataset is required before training.")

elif section == "Model Evaluation":
    st.title("Model Evaluation")
    if not metrics:
        st.info("No model evaluation report exists. Train and evaluate models first.")
    else:
        rows = []
        for name, values in metrics.items():
            rows.append({
                "Model": name,
                "Accuracy": values["accuracy"],
                "Macro Precision": values["precision_macro"],
                "Macro Recall": values["recall_macro"],
                "Macro F1": values["f1_macro"],
                "Weighted F1": values["f1_weighted"],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        for name in metrics:
            matrix_path = REPORTS_DIR / f"confusion_{name.lower().replace(' ', '_')}.png"
            if matrix_path.exists():
                st.subheader(name)
                st.image(str(matrix_path))

elif section == "Intrusion Detection":
    st.title("Intrusion Detection")
    if not models:
        st.info("No trained model is available.")
    else:
        selected = st.selectbox("Trained model", models)
        uploaded = st.file_uploader("Upload feature CSV", type=["csv"], key="predict_upload")
        if uploaded:
            try:
                frame = pd.read_csv(uploaded)
                result = predict_dataframe(frame, selected)
                benign = int(result["Predicted_Category"].str.lower().eq("benign").sum())
                malicious = len(result) - benign
                c1, c2 = st.columns(2)
                c1.metric("Benign flows", benign)
                c2.metric("Suspicious flows", malicious)
                st.dataframe(result, use_container_width=True)
                st.download_button(
                    "Download predictions",
                    result.to_csv(index=False).encode("utf-8"),
                    "nids_predictions.csv",
                    "text/csv",
                )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

elif section == "Explainability":
    st.title("Explainability")
    path = REPORTS_DIR / "feature_importance.png"
    artifacts = DATA_PROCESSED_DIR.parent / "models" / "training_artifacts.joblib"
    if path.exists():
        st.image(str(path))
    else:
        st.info("Feature importance will appear after model training.")
    st.markdown(
        "Built-in Random Forest feature importance identifies features that have the strongest "
        "impact on the trained model's traffic classification."
    )

elif section == "About":
    st.title("About Advanced NIDS")
    st.write(
        "This project uses CICIDS2017 network-flow data to classify benign traffic and "
        "multiple attack categories with ensemble machine-learning methods."
    )
    st.subheader("Algorithms")
    st.write("Random Forest, XGBoost, AdaBoost, Voting Classifier, and Stacking Classifier.")
    st.subheader("Limitations")
    st.warning(
        "This application is an offline CSV analyzer. It does not perform live packet capture "
        "or provide guaranteed real-time protection."
    )
