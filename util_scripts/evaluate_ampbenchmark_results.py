from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

if __name__ == "__main__":
    results_dir = Path("..", "results", "ampbenchmark")

    filename = "ESM.parquet"

    df = pd.read_parquet(results_dir / filename)

    # extract repetition number (0-4)
    df["rep"] = df["ID"].str.extract(r"_rep(\d+)").astype(int)

    # extract true label
    df["y_true"] = df["ID"].str.contains("AMP=1").astype(int)

    # extract negative sampling method from ID (NaN for positives)
    df["id_sampling"] = df["ID"].str.extract(r"sampling_method=([^_]+)")

    df = df[
        (df["y_true"] == 1)
        | ((df["y_true"] == 0) & (df["id_sampling"] == df["training_sampling"]))
    ]

    auroc_values = []
    for _, row_group in df.groupby(["training_sampling", "rep"]):
        y_true = row_group["y_true"].to_numpy()
        y_score = row_group["AMP_probability"].to_numpy()

        auroc = roc_auc_score(y_true, y_score)
        auroc_values.append(auroc)

    auroc_mean = np.mean(auroc_values)
    auroc_std = np.std(auroc_values)

    print(f"AUROC: {auroc_mean:.4f} +- {auroc_std:.4f}")
