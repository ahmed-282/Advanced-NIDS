import argparse
import sys

import pandas as pd

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR
from src.data_loader import (
    clean_dataset,
    detect_csv_files,
    load_cicids_memory_efficient,
    load_raw_datasets,
    save_dataset_report,
    save_processed_dataset,
)
from src.evaluate import evaluate_saved_models, evaluate_training_result
from src.predict import predict_dataframe
from src.train import train_models
from src.utils import LOGGER


def find_training_dataset() -> pd.DataFrame:
    processed = DATA_PROCESSED_DIR / "processed_nids.csv"
    if processed.exists():
        return pd.read_csv(processed)
    data = load_raw_datasets()
    data, report = clean_dataset(data)
    save_processed_dataset(data)
    save_dataset_report(report)
    return data


def detect_target(data: pd.DataFrame) -> str:
    for name in ("label", "attack", "class", "category", "target"):
        if name in data.columns:
            return name
    raise ValueError("No target label column could be detected.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Advanced AI-Powered Network Intrusion Detection System")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--input", type=str, help="CSV input for --predict")
    parser.add_argument("--model", type=str, default="random_forest")
    args = parser.parse_args()

    if not any((args.train, args.evaluate, args.predict)):
        parser.print_help()
        return 0
    try:
        if args.train:
            raw_files = detect_csv_files(DATA_RAW_DIR)
            real_files = [path for path in raw_files if "synthetic" not in path.name.lower()]
            if len(real_files) >= 2:
                train_data, test_data, report = load_cicids_memory_efficient(
                    train_rows=200_000,
                    test_rows=50_000,
                )
                save_processed_dataset(train_data, "processed_nids.csv")
                save_processed_dataset(test_data, "heldout_test.csv")
                save_dataset_report(report)
                target = detect_target(train_data)
                training = train_models(train_data, target, test_data=test_data)
            else:
                data = find_training_dataset()
                target = detect_target(data)
                training = train_models(data, target)
            LOGGER.info("Training completed.")
            if args.evaluate:
                evaluate_training_result(training)
        if args.evaluate and not args.train:
            evaluate_saved_models()
        if args.predict:
            if not args.input:
                raise ValueError("--predict requires --input path/to/input.csv")
            frame = pd.read_csv(args.input)
            predictions = predict_dataframe(frame, args.model)
            output = DATA_PROCESSED_DIR / "predictions.csv"
            predictions.to_csv(output, index=False)
            LOGGER.info("Predictions saved to %s", output)
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
