from pathlib import Path

import numpy as np
import pandas as pd


def load_dataset_results(filename: str) -> tuple[np.ndarray, np.ndarray]:
    results_dir = Path("..", "..", "results", "shuffling")

    df = pd.read_csv(results_dir / filename)
    df = df.sort_values(by="swap_ratio")

    shuffled_vals = df.loc[not df["shuffle_test"], "AUROC"].values
    shuffled_with_test_vals = df[df["shuffle_test"], "AUROC"].values

    return shuffled_vals, shuffled_with_test_vals


if __name__ == "__main__":
    plots_dir = Path("..", "..", "plots")
    plots_dir.mkdir(exist_ok=True)

    # TODO: adapt for model type (ECFP, aminoacid_counts, ESM)

    autopeptideml_shuffled, autopeptideml_shuffled_with_test = load_dataset_results(
        "autopeptideml.csv"
    )
    bert_amp_shuffled, bert_amp_shuffled_with_test = load_dataset_results(
        "bert_amp.csv"
    )
    lrgb_shuffled, lrgb_shuffled_with_test = load_dataset_results("lrgb.csv")
    xuamp_shuffled, xuamp_shuffled_with_test = load_dataset_results("xuamp.csv")

    # TODO: line plot
