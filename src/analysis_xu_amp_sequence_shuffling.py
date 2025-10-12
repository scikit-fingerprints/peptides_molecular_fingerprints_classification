import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit.Chem import Mol
from skfp.preprocessing import MolFromAminoseqTransformer

from common import (evaluate, load_aminoseqs_from_file, mutate_aminosequences,
                    print_df_with_tabs, train_fp_model)


def load_dataset(
    swap_ratio: float,
) -> tuple[list[Mol], list[Mol], np.ndarray, np.ndarray]:
    datasets_dir = Path("../data/Xu_AMP")

    mol_from_seq = MolFromAminoseqTransformer(n_jobs=-1)

    seqs_train_neg = load_aminoseqs_from_file(datasets_dir / "train_negative.fasta")
    seqs_train_pos = load_aminoseqs_from_file(datasets_dir / "train_positive.fasta")
    seqs_train = seqs_train_neg + seqs_train_pos

    seqs_test_neg = load_aminoseqs_from_file(datasets_dir / "test_negative.fasta")
    seqs_test_pos = load_aminoseqs_from_file(datasets_dir / "test_positive.fasta")
    seqs_test = seqs_test_neg + seqs_test_pos
    print(f"Test set size: {len(seqs_test)}")

    print("Mutating training dataset")
    seqs_train = mutate_aminosequences(seqs_train, swap_ratio)

    y_train = np.array([0] * len(seqs_train_neg) + [1] * len(seqs_train_pos))
    y_test = np.array([0] * len(seqs_test_neg) + [1] * len(seqs_test_pos))

    mols_train = mol_from_seq.transform(seqs_train)
    mols_test = mol_from_seq.transform(seqs_test)

    return mols_train, mols_test, y_train, y_test


if __name__ == "__main__":
    df = pd.DataFrame(
        columns=[
            "fingerprint",
            "swap_ratio",
            "accuracy",
            "AUROC",
            "F1",
            "MCC",
            "recall",
            "specificity",
        ]
    )
    if not os.path.exists("../results"):
        os.mkdir("../results")

    for swap_ratio in np.arange(0.0, 1.1, 0.1):
        print("Loading dataset")
        mols_train, mols_test, y_train, y_test = load_dataset(swap_ratio)

        task = "classification"

        metrics_names = ["accuracy", "AUROC", "F1", "MCC", "recall", "specificity"]
        metrics_names_str = "\t".join(metrics_names)

        for fp_name in ["ECFP", "TopologicalTorsion", "RDKit"]:
            print(
                f"Training model with {fp_name} and {swap_ratio * 100}% aminoacids shuffled"
            )
            model = train_fp_model(fp_name, mols_train, y_train, task)

            print("evaluation")
            metrics = evaluate(model, mols_test, y_test)

            results_dict = {name: metrics[name] for name in metrics_names}
            results = pd.DataFrame([results_dict])
            results[metrics_names] = results[metrics_names].round(3)

            print_df_with_tabs(results)

            results_dict["fingerprint"] = fp_name
            results_dict["swap_ratio"] = f"{swap_ratio:.2f}"

            df.loc[len(df)] = results_dict
            df.to_csv("../results/xu_shuffling_results.csv", index=False)

            print("\n")
