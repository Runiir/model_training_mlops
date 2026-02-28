# sklearn + MLOps training example

This example trains a `LogisticRegression` classifier on the built-in sklearn wine dataset and wraps the training flow with practical MLOps controls:

- `DVC` stages version the raw dataset export, processed splits, trained model, evaluation outputs, and packaged deployment bundle.
- `MLflow` records experiment runs, hyperparameters, metrics, model artifacts, and metadata needed to reproduce or promote a model.
- `params.yaml` is the single source of truth for dataset, split, training, and model settings.
- `metrics.json` is produced in a machine-readable format so `dvc metrics show` can compare runs cleanly.
- `deployment/model_bundle/` is built as a deployable artifact with model metadata and rollback hints.

## Project layout

```text
.
|-- .dvc/
|-- dvc.yaml
|-- params.yaml
|-- requirements.txt
|-- Makefile
|-- Dockerfile
`-- src/
    |-- common.py
    |-- prepare_data.py
    |-- train.py
    |-- evaluate.py
    |-- package_model.py
    `-- serve.py
```

## What this example covers

### Data version control

The source data comes from `sklearn.datasets.load_wine`, then `src/prepare_data.py` exports it to `data/raw/wine.csv` and creates versioned train/test splits under `data/processed/`.

Those files are declared as `DVC` outputs in `dvc.yaml`, so every data change is tied to the exact code and params that produced it.

### Reproducible experiments

Reproducibility is enforced by:

- pinned dependencies in `requirements.txt`
- explicit hyperparameters and split settings in `params.yaml`
- deterministic random seeds
- tracked pipeline stages in `dvc.yaml`
- MLflow run metadata saved in `models/training_info.json`

### Metrics and model quality visibility

`src/evaluate.py` writes:

- `reports/metrics.json`
- `reports/classification_report.json`
- `reports/confusion_matrix.csv`
- `reports/predictions.csv`

Use `dvc metrics show` to compare metric outputs across pipeline runs. Use `mlflow ui --backend-store-uri ./mlruns` to inspect experiments locally.

### Deployability and rollback

`src/package_model.py` creates `deployment/model_bundle/` with:

- `model.joblib`
- `metadata.json`

The metadata includes the MLflow run ID, the Git revision if available, dataset hashes, metrics, and serving schema.

For easy rollback, treat Git + DVC as the control plane:

1. Commit every accepted training result.
2. To restore a previous model, check out the older Git revision.
3. Run `dvc checkout` to restore data/model artifacts.
4. Rebuild or redeploy `deployment/model_bundle/`.

## Local setup

If this folder is not already a Git repository, initialize one first because rollback and DVC history work best with Git:

```bash
git init
git add .
git commit -m "Initial MLOps example"
```

Then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run the pipeline

```bash
./.venv/bin/dvc repro
```

This will execute the stages in order:

1. `prepare`
2. `train`
3. `evaluate`
4. `package`

Inspect metrics:

```bash
./.venv/bin/dvc metrics show
```

Inspect the experiment UI:

```bash
./.venv/bin/mlflow ui --backend-store-uri ./mlruns --port 5000
```

## Change a parameter and reproduce

Update `params.yaml`, for example:

- change `split.test_size`
- change `training.random_state`
- change `model.C`
- change `model.max_iter`

Then rerun:

```bash
./.venv/bin/dvc repro
./.venv/bin/dvc metrics show
```

Because the pipeline is parameterized, DVC will only recompute downstream stages affected by the change.

## Serve the packaged model

After `dvc repro`, start the API:

```bash
./.venv/bin/uvicorn src.serve:app --host 0.0.0.0 --port 8080
```

Example prediction request:

```bash
curl -X POST http://127.0.0.1:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "rows": [
      {
        "alcohol": 13.2,
        "malic_acid": 1.78,
        "ash": 2.14,
        "alcalinity_of_ash": 11.2,
        "magnesium": 100.0,
        "total_phenols": 2.65,
        "flavanoids": 2.76,
        "nonflavanoid_phenols": 0.26,
        "proanthocyanins": 1.28,
        "color_intensity": 4.38,
        "hue": 1.05,
        "od280/od315_of_diluted_wines": 3.4,
        "proline": 1050.0
      }
    ]
  }'
```

## Container build

Build a small serving image after the model bundle exists:

```bash
docker build -t wine-mlops-example .
docker run --rm -p 8080:8080 wine-mlops-example
```

## Rollback workflow

Once you have multiple committed model versions:

```bash
git log --oneline
git checkout <good-commit>
./.venv/bin/dvc checkout
```

At that point the restored `deployment/model_bundle/` and `models/model.joblib` correspond to the selected revision.

## Useful commands

```bash
make repro
make metrics
make mlflow-ui
make serve
```
