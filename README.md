# AI-Based Network Anomaly Detection (Version 2)

A documented beginner-friendly machine-learning project. It trains an **Isolation Forest** model to flag unusual records in numeric data and provides a **Streamlit** dashboard.

## Project goals

This project is designed to help a student demonstrate three practical skills:
1. **AI model development:** prepare data, build a machine-learning pipeline, train it and save the trained model.
2. **Working knowledge of AI models:** understand unsupervised learning, Isolation Forest, anomaly scores, contamination and evaluation metrics.
3. **Built an AI model:** implement and run the model locally, test it with data, inspect predictions and document the results.

Do not claim expertise from running the project once. Run it, understand the code, change settings, test different data and be ready to explain your decisions.

## What it does

- Reads a CSV dataset.
- Selects numeric feature columns and excludes ID/label columns.
- Fills missing numeric values with the median.
- Trains an Isolation Forest model.
- Labels each row `Normal` or `Anomaly`.
- Produces an anomaly score for ranking unusual rows.
- Shows a dashboard and downloadable CSV.
- If a valid 0/1 ground-truth label is supplied, evaluates the model on a held-out test split using precision, recall, F1-score and a confusion matrix.

## Folder structure

```text
anomaly_detection_ai_v2/
├── .github/
│   └── workflows/
│       └── ci.yml                  # Automated pytest and training CI workflow
├── app.py                          # Streamlit dashboard
├── train.py                        # Train, evaluate and save model
├── pyproject.toml                  # Project metadata and pytest configuration
├── requirements.txt                # Python dependencies
├── LICENSE                         # MIT License
├── README.md                       # Main documentation
├── .gitattributes                  # Consistent line endings across OSes
├── .gitignore
├── data/
│   └── sample_network_activity.csv
├── src/
│   ├── __init__.py
│   └── anomaly_model.py            # ML pipeline and evaluation functions
├── tests/
│   └── test_model.py               # Automated unit tests
└── outputs/                        # Generated model, metrics and predictions
```

## Requirements

- Windows 10/11, macOS or Linux
- Python 3.10 or newer (Python 3.11/3.12 recommended)
- VS Code (recommended)
- Internet connection for first-time package installation

No GPU, paid API, cloud account or external AI service is required.

## Windows setup (VS Code terminal)

Open the extracted project folder in VS Code. Then run each command:

```powershell
py --version
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, use Command Prompt and run:

```cmd
.venv\Scripts\activate.bat
```

## Run the dashboard

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

1. Keep **Use the included sample dataset** selected.
2. Set the expected anomaly proportion to `0.10` for the included demo data.
3. Click **Train model and detect anomalies**.
4. Inspect the chart and flagged records.
5. Click **Evaluate with labelled test split** to see held-out evaluation metrics.
6. Download the prediction CSV.

## Train and save the model from the terminal

```bash
python train.py
```

The command creates these files in `outputs/`:
- `isolation_forest.joblib` — dictionary containing the fitted model pipeline (`"model"`) and feature list (`"features"`).
- `sample_predictions.csv` — row-level predictions and anomaly scores.
- `evaluation.json` — held-out evaluation metrics.

**Model artifact note:** The saved `.joblib` can be loaded with `joblib.load("outputs/isolation_forest.joblib")` and passed to `predict_with_model()`.

## Run tests

```bash
python -m pytest tests -v
```

## Understand the model

### What is an anomaly?

An anomaly is an observation that differs substantially from the patterns in the rest of the dataset. It may be caused by an error, unusual behaviour or a real event worth investigating. An anomaly is not automatically malicious.

### What is Isolation Forest?

Isolation Forest is an unsupervised machine-learning algorithm. It builds random decision trees. Unusual observations tend to be separated (isolated) from the rest of the data in fewer splits.

### What is unsupervised learning?

The model learns patterns from input features without needing a correct normal/anomaly answer for every training row. In this project, the `is_anomaly` column is deliberately excluded from model features. It is used only when calculating evaluation metrics.

### What does contamination mean?

The contamination setting is an estimate of the proportion of anomalies in the data. It influences the decision threshold and therefore the number of records flagged. It is not the model's measured accuracy or a probability.

### What is an anomaly score?

The score is a relative ranking signal from the model. A higher score in this application means a record is more unusual relative to the fitted model. It is not a probability.

## Dataset dictionary

The included `sample_network_activity.csv` is synthetic teaching data (2,000 rows).

| Column | Meaning | Used as model feature? |
|---|---|---|
| `record_id` | Unique row identifier | No |
| `session_duration` | Session duration measurement | Yes |
| `bytes_sent` | Bytes sent in the session | Yes |
| `bytes_received` | Bytes received in the session | Yes |
| `failed_logins` | Failed login count | Yes |
| `requests_per_minute` | Request rate | Yes |
| `is_anomaly` | Demo ground-truth label: 0 normal, 1 injected anomaly | No; evaluation only |

The sample dataset contains deliberately generated normal and unusual patterns. It is not real traffic and must not be used to claim real-world cybersecurity effectiveness.

## Using your own CSV

Your CSV needs:
- One observation per row.
- At least 10 rows.
- At least one numeric measurement column.
- Consistent units and meaningful measurements.

The app ignores common ID fields (`record_id`, `id`, `row_id`) and label fields (`is_anomaly`, `label`, `target`, `class`). Text columns are not used by this starter version.

If you want evaluation metrics, include a trustworthy binary label column: 0 = normal and 1 = anomaly. Labels are only used for evaluation, not training.

## How the evaluation works

`evaluate_holdout()` splits labelled data into training and test subsets. The model is fitted only on the training features; the labels are withheld from the model. Predictions on the held-out test subset are then compared with its labels to calculate:
- **Precision:** of the rows flagged as anomalies, how many were truly labelled anomalous?
- **Recall:** of all labelled anomalies, how many did the model find?
- **F1-score:** harmonic mean of precision and recall.
- **Confusion matrix:** counts of correct and incorrect normal/anomaly predictions.

The included dataset is synthetic and intentionally separable, so its metrics are a learning demonstration, not evidence of production performance.

## Limitations and responsible use

- The project currently uses numeric tabular features only.
- It is a small educational prototype, not a production security monitoring system.
- Synthetic data cannot represent all real network behaviour.
- The contamination value affects predictions.
- An anomaly alert needs human investigation.
- Do not upload confidential, personal or regulated data to an untrusted environment.
- Validate on representative, independently labelled real-world data before making operational claims.

## Suggested presentation explanation

> I developed a machine-learning anomaly detection application using Python and Scikit-learn. It uses an unsupervised Isolation Forest algorithm to learn patterns in numeric network-activity data and flag observations that differ from those patterns. I built a preprocessing and model pipeline, created a Streamlit dashboard for CSV upload and visualization, and added held-out evaluation using precision, recall, F1-score and a confusion matrix when labelled data is available. The sample data is synthetic, so the project demonstrates the method rather than proving real-world threat detection accuracy.

## Suggested next improvements

1. Test on a recognized, appropriately licensed real dataset.
2. Compare Isolation Forest with Local Outlier Factor and One-Class SVM.
3. Add categorical and timestamp feature processing.
4. Add model versioning and saved-model inference in the dashboard.
5. Add drift monitoring and alert history.
6. Improve evaluation with repeated splits and careful threshold selection.
