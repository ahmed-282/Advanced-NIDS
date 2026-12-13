import json
import time
from pathlib import Path

import numpy as np
import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import MODELS_DIR, REPORTS_DIR
from src.visualization import save_confusion_matrix, save_model_comparison


def evaluate_training_result(training_result: dict) -> dict:
    prepared = training_result["prepared"]
    encoder = prepared["encoder"]
    class_names = encoder.classes_.tolist()
    all_results = {}

    for name, model in training_result["models"].items():
        start = time.perf_counter()
        predictions = model.predict(prepared["X_test"])
        prediction_seconds = time.perf_counter() - start
        report = classification_report(
            prepared["y_test"],
            predictions,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        metrics = {
            "accuracy": float(accuracy_score(prepared["y_test"], predictions)),
            "precision_macro": float(precision_score(prepared["y_test"], predictions, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(prepared["y_test"], predictions, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(prepared["y_test"], predictions, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(prepared["y_test"], predictions, average="weighted", zero_division=0)),
            "classification_report": report,
            "training_seconds": training_result["training"][name]["training_seconds"],
            "prediction_seconds": round(prediction_seconds, 6),
            "confusion_matrix": confusion_matrix(prepared["y_test"], predictions).tolist(),
        }
        all_results[name] = metrics
        save_confusion_matrix(
            np.asarray(metrics["confusion_matrix"]),
            class_names,
            name,
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "model_metrics.json").write_text(
        json.dumps(all_results, indent=2),
        encoding="utf-8",
    )
    save_model_comparison(all_results)
    return all_results


def load_evaluation_report() -> dict:
    path = REPORTS_DIR / "model_metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_saved_models() -> dict:
    from src.predict import list_available_models, load_model

    artifacts = MODELS_DIR / "training_artifacts.joblib"
    if not artifacts.exists():
        raise FileNotFoundError("No training artifacts were found. Run --train first.")
    bundle = joblib.load(artifacts)
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]
    class_names = bundle["class_names"]
    all_results = {}

    for model_name in list_available_models():
        model, _ = load_model(model_name)
        predictions = model.predict(X_test)
        report = classification_report(
            y_test, predictions, target_names=class_names,
            output_dict=True, zero_division=0,
        )
        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
            "classification_report": report,
            "prediction_seconds": 0.0,
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        }
        display_name = model_name.replace("_", " ").title()
        all_results[display_name] = metrics
        save_confusion_matrix(
            np.asarray(metrics["confusion_matrix"]),
            class_names,
            display_name,
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "model_metrics.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8",
    )
    save_model_comparison(all_results)
    return all_results
