# Advanced AI-Powered Network Intrusion Detection System

## 1. Project Overview

Advanced NIDS is an offline CSV-based network-flow analysis system for identifying benign traffic and attack categories in CICIDS2017-style datasets. It uses scikit-learn ensembles and optional XGBoost with leakage-aware preprocessing and a Streamlit dashboard.

## 2. Problem Statement

Large network datasets contain both normal activity and several forms of malicious traffic. A reusable system should normalize labels, preprocess flow features safely, compare models, and produce interpretable results.

## 3. Project Objectives

- Classify CICIDS2017 network flows into Benign, DoS, DDoS, BruteForce, PortScan, WebAttack, Bot, and Other.
- Compare multiple machine-learning models.
- Prevent preprocessing and resampling leakage.
- Provide CLI and web interfaces.
- Clearly separate real CICIDS2017 data from synthetic test data.

## 4. Dataset Description

CICIDS2017 is a labeled intrusion-detection dataset containing network flow statistics and attack labels. Download it from the official Canadian Institute for Cybersecurity website:

https://www.unb.ca/cic/datasets/ids-2017.html

Place downloaded CICIDS2017 CSV files directly in `data/raw/`. The application automatically detects all `*.csv` files.

`data/raw/synthetic_test_data.csv` is synthetic software-test data, not CICIDS2017 data. It must not be used to report real model performance.

The verified environment uses the versions pinned in `requirements.txt`. Packages are installed only in
`D:\Advanced_NIDS\.venv`.

## 5. Dataset Download Instructions

1. Open the official CICIDS2017 dataset page.
2. Download the MachineLearningCSV archive or individual CSV files.
3. Extract the CSV files.
4. Copy the CSV files into `data/raw/`.
5. Run `python main.py --train`.

## 6. Project Architecture

```text
data/raw/          Source CSV files
data/processed/    Cleaned data and predictions
models/            Trained models and preprocessing artifacts
reports/           Metrics and visualizations
outputs/           Optional generated files
src/               Modular data, training, evaluation, and prediction code
tests/             Synthetic-data unit tests
app.py             Streamlit dashboard
main.py            Command-line entry point
```

## 7. Algorithms Used

- Random Forest
- XGBoost
- AdaBoost
- Soft Voting
- Stacking with Logistic Regression final estimator

## 8. Data Preprocessing

The pipeline uses median imputation, standard scaling, duplicate removal, positive/negative infinity replacement, constant-feature removal, and high-correlation feature removal. The preprocessing transformer and feature selector are fitted only on training data. Identifier-like columns and the target column are excluded from model features.

## 9. Feature Selection

Random Forest feature importance provides the built-in explainability method. The training process retains the top configured number of features and saves their importance report. SHAP is optional and is not required for application operation.

## 10. Model Evaluation

The evaluator reports accuracy, macro precision, macro recall, macro F1, weighted F1, classification reports, confusion matrices, training time, and prediction time. Metrics are saved to `reports/model_metrics.json`; figures are saved in `reports/`.

## 11. Install Dependencies

The project uses the existing virtual environment. If it has not already been created in this workspace, exact Windows PowerShell commands are:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Do not modify or delete `.venv` unless explicitly managing the development environment. The prompt environment already provides it where available.

## 12. Run the Project

Activate the environment and run CLI commands:

```powershell
.\.venv\Scripts\Activate.ps1
python main.py --train
python main.py --evaluate
python main.py --predict --input "data\raw\synthetic_test_data.csv" --model random_forest
```

If no real CICIDS2017 CSV exists, `main.py` uses the clearly labeled synthetic CSV in `data/raw/` for software testing.

## 13. Run the Streamlit Dashboard

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

## 14. Training and Predictions

Training loads raw or processed CSV data, detects the label column, performs a stratified split, and saves each model and training artifacts to `models/`. Prediction aligns input columns, applies the saved preprocessing and selector objects, and writes `data/processed/predictions.csv` in CLI mode.

## 15. Expected Input Format

Prediction CSV files should contain the numeric network-flow feature columns used during training. Unexpected columns are ignored, while missing required columns produce a clear error. Common CICIDS2017 feature columns include Flow Duration, Packet Length, Total Fwd Packets, and Total Backward Packets.

## 16. Hardware Considerations

The project uses chunked loading, float32/downcast numeric storage, bounded random forest sizes, feature selection, and a limited test dataset strategy. Full CICIDS2017 training can take time on a 4 GB RAM computer; use controlled row limits and small model selections when necessary.

## 17. Limitations

- No live packet capture or real-time network protection is implemented.
- Model quality depends on data quality and representative attack coverage.
- Small classes can reduce statistical reliability.
- CICIDS2017 is an offline benchmark and may not reflect a specific production network.
- XGBoost and optional packages are used only when available.

## 18. Future Improvements

- Drift monitoring
- Calibrated probability thresholds
- Expanded hyperparameter search
- SHAP integration
- Live feature ingestion
- Model registry and experiment tracking

## Automated Tests

```powershell
python -m pytest tests -q
```

## Verified Validation Results

The environment was validated with Python 3.13.5 and Python 3.13-compatible package versions.
All required imports, source compilation, and 8 automated tests passed.

The real CICIDS2017 audit covered all eight CSV files. The memory-efficient loader created:

- 199,999 training rows
- 50,000 held-out test rows
- Eight mapped label categories
- A separate held-out test reservoir, not used during preprocessing or training

Real held-out metrics saved in `reports/model_metrics.json`:

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Random Forest | 99.136% | 84.082% | 99.123% |
| XGBoost | 99.656% | 83.956% | 99.654% |
| AdaBoost | 90.132% | 35.022% | 87.476% |
| Voting | 99.588% | 83.249% | 99.586% |
| Stacking | 98.624% | 72.826% | 99.074% |

These are measured results from the 50,000-flow held-out CICIDS2017 reservoir. The synthetic test
dataset is used only for software and CLI smoke testing.
