import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, TARGET_COLUMN_CANDIDATES, TEST_SIZE
from src.utils import LOGGER, map_attack_labels, normalize_columns


def detect_csv_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(directory.glob("*.csv"), key=lambda path: path.name.lower())


def detect_target_column(columns: Iterable[str]) -> str | None:
    normalized = {str(column).strip().lower(): column for column in columns}
    for candidate in TARGET_COLUMN_CANDIDATES:
        if candidate in normalized:
            return normalized[candidate]
    for column in columns:
        name = str(column).lower()
        if "label" in name or "attack" in name or "class" in name:
            return column
    return None


def load_csv_files_chunked(
    paths: Iterable[Path],
    chunksize: int = 100_000,
    max_rows: int | None = None,
) -> pd.DataFrame:
    frames = []
    rows_loaded = 0
    for path in paths:
        try:
            for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=True):
                if max_rows is not None:
                    remaining = max_rows - rows_loaded
                    if remaining <= 0:
                        break
                    chunk = chunk.iloc[:remaining]
                normalize_columns(chunk)
                frames.append(chunk)
                rows_loaded += len(chunk)
                if max_rows is not None and rows_loaded >= max_rows:
                    break
        except Exception as exc:
            LOGGER.error("Could not load %s: %s", path, exc)
            raise
        if max_rows is not None and rows_loaded >= max_rows:
            break
    if not frames:
        raise ValueError("No readable CSV data found.")
    data = pd.concat(frames, ignore_index=True)
    del frames
    return data


def load_raw_datasets(
    directory: Path = DATA_RAW_DIR,
    max_rows: int | None = None,
    chunksize: int = 100_000,
) -> pd.DataFrame:
    paths = detect_csv_files(directory)
    if not paths:
        raise FileNotFoundError(f"No CSV files found in {directory}")
    LOGGER.info("Loading %d CSV file(s) in chunks", len(paths))
    return load_csv_files_chunked(paths, chunksize=chunksize, max_rows=max_rows)


def load_cicids_memory_efficient(
    directory: Path = DATA_RAW_DIR,
    train_rows: int = 200_000,
    test_rows: int = 50_000,
    chunksize: int = 25_000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Create memory-safe training and held-out test reservoirs in two passes."""
    import gc

    paths = [
        path for path in detect_csv_files(directory)
        if "synthetic" not in path.name.lower()
    ]
    if not paths:
        raise FileNotFoundError(f"No CICIDS2017 CSV files found in {directory}")

    rng = np.random.default_rng(random_state)
    original_counts = {}
    target_column = None
    duplicate_count = 0
    missing_count = 0
    infinite_count = 0

    def clean_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
        nonlocal duplicate_count, missing_count, infinite_count, target_column
        normalize_columns(chunk)
        duplicate_count += int(chunk.duplicated().sum())
        chunk = chunk.drop_duplicates()
        for column in chunk.select_dtypes(include=["object", "string"]).columns:
            chunk[column] = chunk[column].replace(r"^\s*$", np.nan, regex=True)
        numeric = chunk.select_dtypes(include=[np.number]).columns
        chunk[numeric] = chunk[numeric].replace([np.inf, -np.inf], np.nan)
        if len(numeric):
            infinite_count += int(np.isinf(chunk[numeric].to_numpy(dtype="float64", copy=False)).sum())
        missing_count += int(chunk.isna().sum().sum())
        for column in numeric:
            chunk[column] = pd.to_numeric(chunk[column], errors="coerce")
            chunk[column] = pd.to_numeric(chunk[column], downcast="float")
        target_column = target_column or detect_target_column(chunk.columns)
        if target_column:
            labels = chunk[target_column].fillna("").astype(str).str.strip()
            mapped, _ = map_attack_labels(labels)
            non_null_index = chunk[target_column].notna()
            chunk.loc[non_null_index, target_column] = mapped
        return chunk

    for path in paths:
        try:
            reader = pd.read_csv(path, chunksize=chunksize, low_memory=True, encoding="utf-8")
        except UnicodeDecodeError:
            reader = pd.read_csv(path, chunksize=chunksize, low_memory=True, encoding="cp1252")
        for chunk in reader:
            chunk = clean_chunk(chunk)
            if target_column:
                for label, count in chunk[target_column].value_counts().items():
                    original_counts[str(label)] = original_counts.get(str(label), 0) + int(count)
            del chunk
            gc.collect()

    if not original_counts:
        raise ValueError("No target labels were found in the CICIDS2017 CSV files.")

    total = sum(original_counts.values())
    train_total = min(train_rows, total)
    test_total = min(test_rows, int(round(total * TEST_SIZE)))
    train_quotas = {
        label: max(1, int(round(train_total * count / total)))
        for label, count in original_counts.items()
    }
    test_quotas = {
        label: max(1, int(round(test_total * count / total)))
        for label, count in original_counts.items()
    }

    train_reservoir = {}
    test_reservoir = {}
    train_counts = {}
    test_counts = {}

    def collect_chunk(chunk: pd.DataFrame) -> None:
        if not target_column or target_column not in chunk:
            return
        chunk = chunk.dropna(subset=[target_column])
        for label in chunk[target_column].unique():
            subset = chunk[chunk[target_column] == label]
            label = str(label)
            test_needed = max(0, test_quotas.get(label, 0) - test_counts.get(label, 0))
            train_needed = max(0, train_quotas.get(label, 0) - train_counts.get(label, 0))
            if test_needed:
                test_take = min(test_needed, len(subset))
                positions = rng.choice(len(subset), size=test_take, replace=False)
                test_part = subset.iloc[positions]
                test_reservoir.setdefault(label, []).append(test_part)
                test_counts[label] = test_counts.get(label, 0) + len(test_part)
                remaining = subset.drop(subset.index[positions])
            else:
                remaining = subset
            if train_needed and len(remaining):
                train_take = min(train_needed, len(remaining))
                positions = rng.choice(len(remaining), size=train_take, replace=False)
                train_reservoir.setdefault(label, []).append(remaining.iloc[positions])
                train_counts[label] = train_counts.get(label, 0) + len(remaining.iloc[positions])

    for path in paths:
        try:
            reader = pd.read_csv(path, chunksize=chunksize, low_memory=True, encoding="utf-8")
        except UnicodeDecodeError:
            reader = pd.read_csv(path, chunksize=chunksize, low_memory=True, encoding="cp1252")
        for chunk in reader:
            chunk = clean_chunk(chunk)
            collect_chunk(chunk)
            del chunk
            gc.collect()

    train_parts = [pd.concat(parts, ignore_index=True) for parts in train_reservoir.values()]
    test_parts = [pd.concat(parts, ignore_index=True) for parts in test_reservoir.values()]
    train = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame()
    test = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame()
    del train_parts, test_parts, train_reservoir, test_reservoir

    report = {
        "source_files": len(paths),
        "source_rows": sum(original_counts.values()),
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "duplicate_rows_seen_in_chunks": duplicate_count,
        "missing_values_seen": missing_count,
        "infinite_values_replaced": infinite_count,
        "class_distribution_source": original_counts,
        "class_distribution_training": train[target_column].value_counts().to_dict(),
        "class_distribution_test": test[target_column].value_counts().to_dict(),
        "sampling": "Two-pass chunked class-aware sampling; held-out test sampled separately before preprocessing.",
        "target_column": target_column,
    }
    return train, test, report


def clean_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    frame = data.copy()
    normalize_columns(frame)
    duplicate_count = int(frame.duplicated().sum())
    frame = frame.drop_duplicates()

    for column in frame.select_dtypes(include=["object", "string"]).columns:
        frame[column] = frame[column].replace(r"^\s*$", np.nan, regex=True)

    numeric_columns = frame.select_dtypes(include=[np.number]).columns
    frame[numeric_columns] = frame[numeric_columns].replace([np.inf, -np.inf], np.nan)
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if pd.api.types.is_float_dtype(frame[column]):
            frame[column] = frame[column].astype("float32")
        elif pd.api.types.is_integer_dtype(frame[column]):
            frame[column] = pd.to_numeric(frame[column], downcast="integer")

    target = detect_target_column(frame.columns)
    unmapped_labels = []
    if target:
        frame[target] = frame[target].astype("string")
        mapped, unmapped_labels = map_attack_labels(frame[target].dropna())
        non_null_index = frame[target].dropna().index
        frame.loc[non_null_index, target] = mapped

    report = {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "duplicate_rows_removed": duplicate_count,
        "target_column": target,
        "missing_values": int(frame.isna().sum().sum()),
        "unmapped_original_labels": unmapped_labels,
    }
    return frame, report


def save_processed_dataset(data: pd.DataFrame, filename: str = "processed_nids.csv") -> Path:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_PROCESSED_DIR / filename
    data.to_csv(path, index=False)
    LOGGER.info("Saved processed dataset to %s", path)
    return path


def save_dataset_report(report: dict, filename: str = "dataset_report.json") -> Path:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_PROCESSED_DIR / filename
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
