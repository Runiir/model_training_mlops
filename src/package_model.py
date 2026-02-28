from __future__ import annotations

import shutil
from pathlib import Path

from src.common import (
    PROJECT_ROOT,
    dump_json,
    ensure_dir,
    file_sha256,
    load_params,
    read_json,
    utc_now_iso,
)

MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
TRAINING_INFO_PATH = PROJECT_ROOT / "models" / "training_info.json"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
CLASSIFICATION_REPORT_PATH = PROJECT_ROOT / "reports" / "classification_report.json"
MODEL_BUNDLE_DIR = PROJECT_ROOT / "deployment" / "model_bundle"
MODEL_BUNDLE_MODEL_PATH = MODEL_BUNDLE_DIR / "model.joblib"
MODEL_BUNDLE_METADATA_PATH = MODEL_BUNDLE_DIR / "metadata.json"


def main() -> None:
    params = load_params()
    training_info = read_json(TRAINING_INFO_PATH)
    metrics = read_json(METRICS_PATH)
    classification_report = read_json(CLASSIFICATION_REPORT_PATH)

    if MODEL_BUNDLE_DIR.exists():
        shutil.rmtree(MODEL_BUNDLE_DIR)

    ensure_dir(MODEL_BUNDLE_DIR)
    shutil.copy2(MODEL_PATH, MODEL_BUNDLE_MODEL_PATH)

    metadata = {
        "packaged_at": utc_now_iso(),
        "model_file": "model.joblib",
        "model_sha256": file_sha256(MODEL_BUNDLE_MODEL_PATH),
        "mlflow_run_id": training_info["mlflow_run_id"],
        "mlflow_model_uri": training_info["mlflow_model_uri"],
        "git": training_info["git"],
        "features": training_info["feature_names"],
        "label_column": training_info["label_column"],
        "class_labels": training_info["class_labels"],
        "training_info": training_info,
        "metrics": metrics,
        "classification_report": classification_report,
        "params": params,
        "rollback_hint": "git checkout <commit> && dvc checkout",
    }

    dump_json(MODEL_BUNDLE_METADATA_PATH, metadata)


if __name__ == "__main__":
    main()
