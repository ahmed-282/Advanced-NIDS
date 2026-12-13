from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COLUMN_CANDIDATES = ("label", "attack", "class", "category", "target")

for directory in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, OUTPUTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
