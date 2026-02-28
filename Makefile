PYTHON ?= python3

.PHONY: setup repro metrics mlflow-ui serve clean-artifacts

setup:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

repro:
	.venv/bin/dvc repro

metrics:
	.venv/bin/dvc metrics show

mlflow-ui:
	.venv/bin/mlflow ui --backend-store-uri ./mlruns --port 5000

serve:
	.venv/bin/uvicorn src.serve:app --host 0.0.0.0 --port 8080

clean-artifacts:
	rm -rf data/raw data/processed data/metadata models reports deployment/model_bundle mlruns
