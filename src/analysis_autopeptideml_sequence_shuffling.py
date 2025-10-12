import os
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
from skfp.preprocessing import MolFromAminoseqTransformer

from common import evaluate, mutate_aminosequences, train_fp_model


def load_datasets(
    swap_ratio: float,
) -> dict[str, tuple[list[str], list[str], np.ndarray, np.ndarray]]:
    datasets_dir = Path("..", "data", "AutoPeptideML")
    dataset_names = sorted(os.listdir(datasets_dir))

    datasets = {}
    for name in dataset_names:
        train_filepath = datasets_dir / name / "splits" / "train.csv"
        test_filepath = datasets_dir / name / "splits" / "test.csv"

        df_train = pd.read_csv(train_filepath)
        df_test = pd.read_csv(test_filepath)

        seqs_train = df_train["sequence"]
        seqs_test = df_test["sequence"]

        seqs_train = mutate_aminosequences(seqs_train, swap_ratio)

        y_train = df_train["Y"]
        y_test = df_test["Y"]

        datasets[name] = (seqs_train, seqs_test, y_train, y_test)

    return datasets


if __name__ == "__main__":
    np.random.seed(0)
    df = pd.DataFrame(
        columns=[
            "fingerprint",
            "swap_ratio",
            "accuracy",
            "balanced_accuracy",
            "recall",
            "specificity",
            "precision",
            "F1",
            "MCC",
            "AUROC",
        ]
    )

    if not os.path.exists("../results"):
        os.mkdir("../results")

    for swap_ratio in np.arange(0.0, 1.1, 0.1):
        print(f"loading dataset with swap ratio: {swap_ratio}")
        datasets = load_datasets(swap_ratio)

        mol_from_seq = MolFromAminoseqTransformer(n_jobs=-1)

        for fp_name in ["ECFP", "TopologicalTorsion", "RDKit"]:
            print(f"processing with {fp_name}")
            all_metrics = []
            for dataset_name, (
                seqs_train,
                seqs_test,
                y_train,
                y_test,
            ) in datasets.items():
                print(dataset_name)

                mols_train = mol_from_seq.transform(seqs_train)
                mols_test = mol_from_seq.transform(seqs_test)

                model = train_fp_model(
                    fp_name,
                    mols_train,
                    y_train,
                    task="classification",
                )
                metrics = evaluate(model, mols_test, y_test)

                for name, value in metrics.items():
                    print(f"\t{name}: {value:.3f}")
                print()

                all_metrics.append(metrics)
                metrics = copy(metrics)

                metrics["fingerprint"] = fp_name
                metrics["swap_ratio"] = f"{swap_ratio:.2f}"

                df.loc[len(df)] = metrics
                df.to_csv("../results/autopeptideml_shuffling_results.csv", index=False)

            print("Overall metrics:")
            all_metrics = pd.DataFrame(all_metrics)
            for name in all_metrics:
                mean = all_metrics[name].mean()
                std = all_metrics[name].std()
                print(f"{name}: {mean:.3f} +- {std:.3f}")
