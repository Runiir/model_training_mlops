from __future__ import annotations

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.common import PROJECT_ROOT, dump_json, ensure_dir, load_params, read_json

TEST_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
TRAINING_INFO_PATH = PROJECT_ROOT / "models" / "training_info.json"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
CLASSIFICATION_REPORT_PATH = PROJECT_ROOT / "reports" / "classification_report.json"
CONFUSION_MATRIX_PATH = PROJECT_ROOT / "reports" / "confusion_matrix.csv"
PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "predictions.csv"


def main() -> None:
    params = load_params()
    training_info = read_json(TRAINING_INFO_PATH)

    test_frame = pd.read_csv(TEST_DATA_PATH)
    feature_names = training_info["feature_names"]
    X_test = test_frame[feature_names]
    y_test = test_frame["label"]

    model = joblib.load(MODEL_PATH)
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 6),
        "precision_macro": round(float(precision_score(y_test, predictions, average="macro")), 6),
        "recall_macro": round(float(recall_score(y_test, predictions, average="macro")), 6),
        "f1_macro": round(float(f1_score(y_test, predictions, average="macro")), 6),
    }

    ensure_dir(METRICS_PATH.parent)
    dump_json(METRICS_PATH, metrics)
    dump_json(
        CLASSIFICATION_REPORT_PATH,
        classification_report(y_test, predictions, output_dict=True),
    )

    confusion = confusion_matrix(y_test, predictions, labels=training_info["class_labels"])
    confusion_frame = pd.DataFrame(
        confusion,
        index=[f"true_{label}" for label in training_info["class_labels"]],
        columns=[f"pred_{label}" for label in training_info["class_labels"]],
    )
    confusion_frame.to_csv(CONFUSION_MATRIX_PATH, index=True)

    prediction_frame = pd.DataFrame(
        {
            "y_true": y_test,
            "y_pred": predictions,
        }
    )
    prediction_frame.to_csv(PREDICTIONS_PATH, index=False)

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    with mlflow.start_run(run_id=training_info["mlflow_run_id"]):
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(CLASSIFICATION_REPORT_PATH, artifact_path="evaluation")
        mlflow.log_artifact(CONFUSION_MATRIX_PATH, artifact_path="evaluation")
        mlflow.log_artifact(PREDICTIONS_PATH, artifact_path="evaluation")


if __name__ == "__main__":
    main()
