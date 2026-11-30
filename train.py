"""Train and evaluate the project model using the included demonstration data."""
from pathlib import Path
import json
import joblib
import pandas as pd
from src.anomaly_model import fit_model, evaluate_holdout

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "sample_network_activity.csv"
OUT = ROOT / "outputs"


def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(DATA)

    # Evaluation uses a held-out test split. Labels are not model inputs.
    _, metrics, features = evaluate_holdout(data, contamination=0.10)
    print("Held-out evaluation:")
    print(json.dumps(metrics, indent=2))

    # Train final model on all rows for the dashboard/demo.
    model, results, features = fit_model(data, contamination=0.10)
    joblib.dump({"model": model, "features": features}, OUT / "isolation_forest.joblib")
    results.to_csv(OUT / "sample_predictions.csv", index=False)
    (OUT / "evaluation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved model and results in: {OUT}")


if __name__ == "__main__":
    main()
