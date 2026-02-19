from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from analyses_length_split.utils import (
    does_experiment_exist,
    evaluate_length_split_experiment,
    get_length_splits_idxs,
)
from data_loading.autopeptideml import load_autopeptideml_datasets


def run_autopeptideml_length_split_experiment(
    model_type: Literal["ECFP", "aminoacid_counts", "ESM"] = "ECFP",
) -> None:
    results_dir = Path("..", "..", "results", "length_split")
    results_dir.mkdir(exist_ok=True)
    output_file = results_dir / f"autopeptideml_{model_type}.csv"

    # use existing results to avoid recomputing experiments
    try:
        df = pd.read_csv(output_file)
    except FileNotFoundError:
        df = pd.DataFrame(columns=["dataset_name", "fold_idx", "y_pos_perc", "MCC"])

    datasets = load_autopeptideml_datasets()

    for dataset_name, (seqs_train, seqs_test, y_train, y_test) in datasets.items():
        print(f"\tDataset {dataset_name}")

        seqs = np.concatenate((seqs_train, seqs_test))
        y = np.concatenate((y_train, y_test))

        folds = get_length_splits_idxs(seqs)

        for fold_idx, test_idxs in enumerate(folds):
            train_idxs = np.concatenate([folds[i] for i in range(5) if i != fold_idx])

            seqs_train = seqs[train_idxs]
            seqs_test = seqs[test_idxs]

            y_train = y[train_idxs]
            y_test = y[test_idxs]

            if does_experiment_exist(df, fold_idx, dataset_name):
                print("\tResult found, skipping")
                continue

            result = evaluate_length_split_experiment(
                seqs_train,
                seqs_test,
                y_train,
                y_test,
                fold_idx,
                dataset_name,
                model_type,
            )
            df = pd.concat([df, result], ignore_index=True)
            df.to_csv(output_file, index=False)

    # get average per fold index
    df = get_avg_per_fold(df, model_type)
    df.to_csv(output_file, index=False)


def get_avg_per_fold(df: pd.DataFrame, model_type: str) -> pd.DataFrame:
    df_avg = df[["fold_idx", "MCC"]].groupby("fold_idx").mean()
    df_avg["dataset_name"] = "overall_average"
    df_avg["model_type"] = model_type
    df_avg = df_avg.reset_index()
    df = pd.concat([df, df_avg], ignore_index=True)
    df = df.drop_duplicates()
    return df


if __name__ == "__main__":
    for model_type in ["ECFP", "aminoacid_counts", "ESM"]:
        print(model_type)
        run_autopeptideml_length_split_experiment(model_type=model_type)
