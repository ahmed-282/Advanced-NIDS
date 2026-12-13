import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.config import MODELS_DIR, RANDOM_STATE, TEST_SIZE
from src.feature_selection import select_features
from src.preprocessing import build_preprocessor, is_identifier_column, remove_constant_features
from src.preprocessing import remove_correlated_features
from src.utils import LOGGER
from src.visualization import save_feature_importance


def prepare_training_data(
    data: pd.DataFrame,
    target_column: str,
    max_features: int = 40,
    test_data: pd.DataFrame | None = None,
) -> dict:
    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' was not found.")
    y_raw = data[target_column].dropna().astype(str)
    X = data.loc[y_raw.index].drop(columns=[target_column])
    X = X.loc[:, [column for column in X.columns if not is_identifier_column(column)]]
    X = X.select_dtypes(include=[np.number]).copy()
    if X.shape[1] == 0:
        raise ValueError("No usable numeric features remain after preprocessing.")
    class_counts = y_raw.value_counts()
    insufficient = class_counts[class_counts < 2].to_dict()
    if len(class_counts) < 2:
        raise ValueError("At least two target classes are required.")

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    if test_data is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
        )
    else:
        if target_column not in test_data.columns:
            raise ValueError("Target column not found in held-out test data.")
        y_test_raw = test_data[target_column].dropna().astype(str)
        X_test = test_data.loc[y_test_raw.index].drop(columns=[target_column])
        X_test = X_test.loc[:, [column for column in X_test.columns if not is_identifier_column(column)]]
        X_test = X_test.select_dtypes(include=[np.number]).copy()
        X_train = X
        y_train = y
        y_test = encoder.transform(y_test_raw)
    X_train, constant_removed = remove_constant_features(X_train)
    X_test = X_test.drop(columns=[column for column in X_test.columns if column not in X_train.columns])
    X_train, correlated_removed = remove_correlated_features(X_train)
    X_test = X_test.drop(columns=[column for column in X_test.columns if column not in X_train.columns])
    preprocessor = build_preprocessor(X_train.columns.tolist())
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    selector, selection = select_features(
        X_train_processed,
        y_train,
        X_train.columns.tolist(),
        max_features=max_features,
    )
    X_train_selected = selector.transform(X_train_processed)
    X_test_selected = selector.transform(X_test_processed)

    return {
        "X_train": X_train_selected,
        "X_test": X_test_selected,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": X_train.columns.tolist(),
        "selected_names": selection.selected_names,
        "importances": selection.importances,
        "constant_removed": constant_removed,
        "correlated_removed": correlated_removed,
        "insufficient_classes": insufficient,
        "encoder": encoder,
        "preprocessor": preprocessor,
        "selector": selector,
    }


def build_models(num_classes: int = 8) -> dict:
    rf = RandomForestClassifier(
        n_estimators=220,
        max_depth=24,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=2,
        random_state=RANDOM_STATE,
    )
    ada = AdaBoostClassifier(
        n_estimators=150,
        learning_rate=0.5,
        random_state=RANDOM_STATE,
    )
    logistic = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    models = {
        "Random Forest": rf,
        "AdaBoost": ada,
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=180,
            max_depth=6,
            learning_rate=0.10,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=num_classes,
            n_jobs=2,
            random_state=RANDOM_STATE,
            eval_metric="mlogloss",
        )
    except ImportError:
        LOGGER.warning("XGBoost is unavailable; skipped.")

    voting_estimators = [
        ("rf", RandomForestClassifier(
            n_estimators=120, max_depth=20, class_weight="balanced_subsample",
            n_jobs=2, random_state=RANDOM_STATE)),
        ("logistic", logistic),
    ]
    if "XGBoost" in models:
        voting_estimators.append(("xgb", models["XGBoost"]))
    models["Voting"] = VotingClassifier(
        estimators=voting_estimators,
        voting="soft",
        n_jobs=2,
    )
    models["Stacking"] = StackingClassifier(
        estimators=voting_estimators,
        final_estimator=LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        cv=3,
        n_jobs=2,
        passthrough=False,
    )
    return models


def train_models(
    data: pd.DataFrame,
    target_column: str,
    selected_models: list[str] | None = None,
    max_features: int = 40,
    test_data: pd.DataFrame | None = None,
) -> dict:
    prepared = prepare_training_data(
        data, target_column, max_features=max_features, test_data=test_data,
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    trained_models = {}
    available_models = build_models(num_classes=len(prepared["encoder"].classes_))
    if selected_models:
        available_models = {
            name: model for name, model in available_models.items()
            if name in selected_models
        }
    for name, model in available_models.items():
        LOGGER.info("Training %s", name)
        start = time.perf_counter()
        model.fit(prepared["X_train"], prepared["y_train"])
        training_seconds = time.perf_counter() - start
        trained_models[name] = model
        results[name] = {"training_seconds": round(training_seconds, 4)}

    bundle = {
        "preprocessor": prepared["preprocessor"],
        "selector": prepared["selector"],
        "feature_names": prepared["feature_names"],
        "selected_names": prepared["selected_names"],
        "label_encoder": prepared["encoder"],
        "importances": prepared["importances"],
        "class_counts": data[target_column].value_counts().to_dict(),
        "constant_removed": prepared["constant_removed"],
        "correlated_removed": prepared["correlated_removed"],
        "insufficient_classes": prepared["insufficient_classes"],
        "X_test": prepared["X_test"],
        "y_test": prepared["y_test"],
        "class_names": prepared["encoder"].classes_.tolist(),
    }
    for name, model in trained_models.items():
        joblib.dump(
            {"model": model, "metadata": bundle},
            MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib",
        )
    joblib.dump(bundle, MODELS_DIR / "training_artifacts.joblib")
    save_feature_importance(prepared["importances"])
    return {"models": trained_models, "prepared": prepared, "training": results}
