from __future__ import annotations

from pathlib import Path

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from src.common import PROJECT_ROOT, dump_json, ensure_dir, load_params

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "wine.csv"
TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
DATASET_INFO_PATH = PROJECT_ROOT / "data" / "metadata" / "dataset_info.json"


def write_csv(path: Path, dataframe) -> None:
    ensure_dir(path.parent)
    dataframe.to_csv(path, index=False)


def main() -> None:
    params = load_params()
    dataset_name = params["dataset"]["name"]

    if dataset_name != "wine":
        raise ValueError(f"Unsupported dataset '{dataset_name}'. This example expects 'wine'.")

    split_config = params["split"]

    wine = load_wine(as_frame=True)
    dataframe = wine.frame.rename(columns={"target": "label"})

    train_frame, test_frame = train_test_split(
        dataframe,
        test_size=split_config["test_size"],
        random_state=split_config["random_state"],
        stratify=dataframe["label"],
    )

    write_csv(RAW_DATA_PATH, dataframe)
    write_csv(TRAIN_DATA_PATH, train_frame)
    write_csv(TEST_DATA_PATH, test_frame)

    dump_json(
        DATASET_INFO_PATH,
        {
            "source": "sklearn.datasets.load_wine",
            "dataset_name": dataset_name,
            "feature_names": list(wine.feature_names),
            "target_names": wine.target_names.tolist(),
            "label_column": "label",
            "records_total": int(len(dataframe)),
            "records_train": int(len(train_frame)),
            "records_test": int(len(test_frame)),
            "test_size": split_config["test_size"],
            "random_state": split_config["random_state"],
        },
    )


if __name__ == "__main__":
    main()
