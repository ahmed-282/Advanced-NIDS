from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.utils import normalize_columns


def list_available_models() -> list[str]:
    return sorted(
        path.stem
        for path in MODELS_DIR.glob("*.joblib")
        if path.stem != "training_artifacts"
    )


def load_model(model_name: str) -> tuple[object, dict]:
    normalized = model_name.lower().replace(" ", "_")
    path = MODELS_DIR / f"{normalized}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found: {path}")
    bundle = joblib.load(path)
    return bundle["model"], bundle["metadata"]


def predict_dataframe(
    frame: pd.DataFrame,
    model_name: str,
) -> pd.DataFrame:
    model, metadata = load_model(model_name)
    aligned_input = frame.copy()
    normalize_columns(aligned_input)
    missing = [name for name in metadata["feature_names"] if name not in aligned_input.columns]
    if missing:
        raise ValueError(
            "The input is missing required feature columns. "
            f"Missing: {', '.join(missing[:12])}"
        )
    X = aligned_input[metadata["feature_names"]].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    transformed = metadata["preprocessor"].transform(X)
    selected = metadata["selector"].transform(transformed)
    encoded = model.predict(selected)
    labels = metadata["label_encoder"].inverse_transform(encoded)

    output = frame.copy()
    output["Predicted_Category"] = labels
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(selected)
        output["Prediction_Confidence"] = probabilities.max(axis=1)
    else:
        output["Prediction_Confidence"] = np.nan
    output["Suspicious"] = output["Predicted_Category"].str.lower().ne("benign")
    return output
