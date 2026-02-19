import os
from pathlib import Path

import numpy as np
import pandas as pd


def load_autopeptideml_datasets() -> dict[
    str, tuple[list[str], list[str], np.ndarray, np.ndarray]
]:
    datasets_dir = Path("..", "..", "data", "AutoPeptideML")
    dataset_names = sorted(os.listdir(datasets_dir))

    datasets = {}
    for name in dataset_names:
        train_filepath = datasets_dir / name / "splits" / "train.csv"
        test_filepath = datasets_dir / name / "splits" / "test.csv"

        df_train = pd.read_csv(train_filepath)
        df_test = pd.read_csv(test_filepath)

        seqs_train = df_train["sequence"].values
        seqs_test = df_test["sequence"].values

        y_train = df_train["Y"].values
        y_test = df_test["Y"].values

        datasets[name] = (seqs_train, seqs_test, y_train, y_test)

    return datasets
