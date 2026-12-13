import pandas as pd
import pytest

from src.predict import list_available_models
from src.train import prepare_training_data
from src.predict import predict_dataframe


def test_prepare_training_data():
    frame = pd.DataFrame({
        "Duration": [1, 2, 3, 4, 5, 6, 7, 8],
        "Bytes": [10, 20, 30, 40, 50, 60, 70, 80],
        "Packets": [1, 2, 1, 3, 2, 4, 3, 5],
        "Label": ["Benign"] * 4 + ["DoS"] * 4,
    })
    prepared = prepare_training_data(frame, "Label")
    assert prepared["X_train"].shape[0] == 6
    assert prepared["X_test"].shape[0] == 2
    assert prepared["encoder"].classes_.tolist() == ["Benign", "DoS"]


def test_model_listing_is_safe_before_training():
    assert isinstance(list_available_models(), list)


def test_prediction_rejects_missing_model():
    with pytest.raises(FileNotFoundError):
        predict_dataframe(pd.DataFrame({"Duration": [1]}), "missing_model")
