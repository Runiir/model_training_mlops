from __future__ import annotations

from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common import (
    PROJECT_ROOT,
    dump_json,
    ensure_dir,
    file_sha256,
    get_git_metadata,
    load_params,
    read_json,
    set_random_seed,
    utc_now_iso,
)

TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
DATASET_INFO_PATH = PROJECT_ROOT / "data" / "metadata" / "dataset_info.json"
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
TRAINING_INFO_PATH = PROJECT_ROOT / "models" / "training_info.json"


def build_model(params: dict) -> Pipeline:
    model_config = params["model"]

    if model_config["type"] != "LogisticRegression":
        raise ValueError("This example only supports LogisticRegression.")

    classifier = LogisticRegression(
        C=model_config["C"],
        max_iter=model_config["max_iter"],
        random_state=params["training"]["random_state"],
    )

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )


def main() -> None:
    params = load_params()
    set_random_seed(params["training"]["random_state"])

    train_frame = pd.read_csv(TRAIN_DATA_PATH)
    dataset_info = read_json(DATASET_INFO_PATH)
    feature_names = [column for column in train_frame.columns if column != "label"]

    X_train = train_frame[feature_names]
    y_train = train_frame["label"]

    model = build_model(params)

    tracking_uri = params["mlflow"]["tracking_uri"]
    artifact_path = params["mlflow"]["artifact_path"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(params["training"]["experiment_name"])

    with mlflow.start_run(run_name=params["training"]["run_name"]) as run:
        model.fit(X_train, y_train)

        signature = infer_signature(X_train, model.predict(X_train.head(5)))

        mlflow.log_params(
            {
                "dataset_name": params["dataset"]["name"],
                "split_test_size": params["split"]["test_size"],
                "split_random_state": params["split"]["random_state"],
                "model_type": params["model"]["type"],
                "model_C": params["model"]["C"],
                "model_max_iter": params["model"]["max_iter"],
                "training_random_state": params["training"]["random_state"],
            }
        )

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path=artifact_path,
            signature=signature,
            input_example=X_train.head(3),
        )

        ensure_dir(MODEL_PATH.parent)
        joblib.dump(model, MODEL_PATH)

        training_info = {
            "trained_at": utc_now_iso(),
            "mlflow_tracking_uri": tracking_uri,
            "mlflow_experiment_id": run.info.experiment_id,
            "mlflow_run_id": run.info.run_id,
            "mlflow_artifact_uri": run.info.artifact_uri,
            "mlflow_model_uri": f"runs:/{run.info.run_id}/{artifact_path}",
            "feature_names": feature_names,
            "label_column": "label",
            "class_labels": sorted(y_train.unique().tolist()),
            "train_rows": int(len(train_frame)),
            "train_dataset_sha256": file_sha256(TRAIN_DATA_PATH),
            "dataset_info": dataset_info,
            "git": get_git_metadata(),
        }

        dump_json(TRAINING_INFO_PATH, training_info)
        mlflow.log_dict(training_info, "training/training_info.json")
        mlflow.log_artifact(DATASET_INFO_PATH, artifact_path="training")


if __name__ == "__main__":
    main()
