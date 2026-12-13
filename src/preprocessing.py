from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


IDENTIFIER_TOKENS = ("id", "flow_id", "timestamp", "date", "time")


@dataclass
class PreparedData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    label_encoder: LabelEncoder
    preprocessor: ColumnTransformer


def is_identifier_column(name: str) -> bool:
    normalized = name.lower()
    return any(token == normalized or normalized.endswith("_" + token) for token in IDENTIFIER_TOKENS)


def remove_constant_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    constants = [column for column in frame.columns if frame[column].nunique(dropna=True) <= 1]
    return frame.drop(columns=constants), constants


def remove_correlated_features(frame: pd.DataFrame, threshold: float = 0.95) -> tuple[pd.DataFrame, list[str]]:
    numeric = frame.select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        return frame, []
    correlation = numeric.corr().abs()
    upper = correlation.where(np.triu(np.ones(correlation.shape), k=1).astype(bool))
    removed = [column for column in upper.columns if (upper[column] > threshold).any()]
    return frame.drop(columns=removed), removed


def build_preprocessor(feature_names: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(
        transformers=[("numeric", numeric_pipeline, feature_names)],
        remainder="drop",
    )
