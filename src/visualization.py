from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import REPORTS_DIR

sns.set_theme(style="darkgrid")


def save_confusion_matrix(matrix, class_names: list[str], model_name: str) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    path = REPORTS_DIR / f"confusion_{model_name.lower().replace(' ', '_')}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def save_model_comparison(results: dict) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "Model": name,
            "Accuracy": metrics["accuracy"],
            "Macro F1": metrics["f1_macro"],
            "Weighted F1": metrics["f1_weighted"],
        }
        for name, metrics in results.items()
    ]
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 6))
    frame.set_index("Model")[["Accuracy", "Macro F1", "Weighted F1"]].plot(
        kind="bar",
        ax=ax,
        color=["#42A5F5", "#26C6DA", "#7E57C2"],
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    path = REPORTS_DIR / "model_comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def save_class_distribution(data: pd.Series, title: str = "Class Distribution") -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    counts = data.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    counts.plot(kind="bar", ax=ax, color="#42A5F5")
    ax.set_ylabel("Flows")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    path = REPORTS_DIR / "class_distribution.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def save_feature_importance(importances: pd.Series) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    top = importances.head(20).sort_values()
    fig, ax = plt.subplots(figsize=(9, 7))
    top.plot(kind="barh", ax=ax, color="#26C6DA")
    ax.set_xlabel("Importance")
    ax.set_title("Top Feature Importances")
    fig.tight_layout()
    path = REPORTS_DIR / "feature_importance.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
