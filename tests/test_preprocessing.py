import pandas as pd
import numpy as np

from src.data_loader import clean_dataset
from src.preprocessing import (
    build_preprocessor,
    remove_constant_features,
    remove_correlated_features,
)
from src.utils import map_attack_label, normalize_label


def test_label_normalization():
    assert normalize_label("  DoS-Hulk  ") == "doshulk"
    assert normalize_label("WEB_ATTACK_SQL_Injection") == "webattacksqlinjection"


def test_label_mapping():
    assert map_attack_label("BENIGN") == "Benign"
    assert map_attack_label("DDoS") == "DDoS"
    assert map_attack_label("FTP-Patator") == "BruteForce"
    assert map_attack_label("Web Attack XSS") == "WebAttack"
    assert map_attack_label("Infiltration") == "Other"


def test_missing_and_duplicate_handling():
    frame = pd.DataFrame({
        "Flow ID": ["1", "1", "2"],
        "Duration": [1.0, 1.0, np.inf],
        "Label": ["BENIGN", "BENIGN", "DDoS"],
    })
    cleaned, report = clean_dataset(frame)
    assert len(cleaned) == 2
    assert report["duplicate_rows_removed"] == 1
    assert cleaned["duration"].isna().sum() >= 1


def test_feature_preprocessing_and_removal():
    frame = pd.DataFrame({
        "a": [1.0, 2.0, 3.0, 4.0],
        "b": [1.0, 1.0, 1.0, 1.0],
        "c": [1.0, 2.0, 4.0, 8.0],
    })
    no_constant, constants = remove_constant_features(frame)
    assert constants == ["b"]
    no_correlated, correlated = remove_correlated_features(no_constant, threshold=0.99)
    assert len(no_correlated.columns) == len(no_constant.columns)
    preprocessor = build_preprocessor(no_constant.columns.tolist())
    transformed = preprocessor.fit_transform(no_constant)
    assert transformed.shape[1] == 2


def test_infinite_and_missing_values_are_handled():
    frame = pd.DataFrame({
        "Value": [1.0, np.inf, -np.inf, np.nan],
        "Label": ["BENIGN", "DoS Hulk", "DDoS", "PortScan"],
    })
    cleaned, report = clean_dataset(frame)
    assert cleaned["value"].isna().sum() >= 3
    assert report["missing_values"] >= 3
