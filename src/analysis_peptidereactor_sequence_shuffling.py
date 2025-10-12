import os
from pathlib import Path

import numpy as np
import pandas as pd
from skfp.preprocessing import MolFromAminoseqTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, make_scorer, matthews_corrcoef
from sklearn.model_selection import (
    ParameterGrid,
    RepeatedStratifiedKFold,
    cross_val_score,
)
from tqdm import tqdm

from common import get_fp_by_name, load_aminoseqs_from_file, mutate_aminosequences


def load_datasets() -> dict[str, tuple[list[str], np.ndarray]]:
    datasets_dir = Path("../data/PeptideReactor")
    dataset_names = sorted(os.listdir(datasets_dir))

    datasets = {}
    for name in dataset_names:
        seqs_filepath = datasets_dir / name / "seqs.fasta"
        seqs = load_aminoseqs_from_file(seqs_filepath)

        labels_filepath = datasets_dir / name / "classes.txt"
        labels = pd.read_csv(labels_filepath, index_col=False, header=None)
        labels = labels.values.ravel()

        datasets[name] = (seqs, labels)

    return datasets


def get_repeated_kfold_score(
    mols: np.array, mols_shuffled: np.array, y: np.array, fp_name: str
) -> float:
    fp_cls, fp_params_grid = get_fp_by_name(fp_name)

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

    # 50 score arrays for each hyperparameter grid. We store mcc and f1
    # At the end we aggregate each of the 50 lists into 50 values by keeping the f1 for the highest mcc
    scores = [[] for _ in range(50)]

    for param_set in list(ParameterGrid(fp_params_grid)):
        fp_cls.set_params(**param_set)

        fps_shuffled = fp_cls.transform(mols_shuffled)
        fps = fp_cls.transform(mols)

        for i, (train_index, test_index) in tqdm(
            enumerate(cv.split(mols, y)), total=50
        ):
            fps_train = fps_shuffled[train_index]
            fps_test = fps[test_index]
            y_train = y[train_index]
            y_test = y[test_index]

            clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)

            mcc_scores = cross_val_score(
                clf,
                fps_train,
                y_train,
                cv=5,
                n_jobs=-1,
                scoring=make_scorer(matthews_corrcoef),
            )
            avg_mcc = np.mean(mcc_scores)

            clf.fit(fps_train, y_train)
            y_pred = clf.predict(fps_test)
            f1 = f1_score(y_test, y_pred)

            scores[i].append((avg_mcc, f1))

    scores = np.array(scores)
    mcc = scores[:, :, 0]
    f1 = scores[:, :, 1]

    # Find index of the highest mcc for each of the 50 splits
    # Here we chose the best hyperparameter set for each split of the dataset
    max_mcc_idx = np.argmax(mcc, axis=1)
    f1_values = f1[np.arange(50), max_mcc_idx]

    # PeptideReactor reports median metric over 50 measured test values
    median_f1 = np.median(f1_values)
    return median_f1


if __name__ == "__main__":
    np.random.seed(0)
    if os.path.exists("../results/peptidereactor_shuffling_results.csv"):
        df = pd.read_csv("../results/peptidereactor_shuffling_results.csv", dtype=str)
    else:
        df = pd.DataFrame(columns=["fingerprint", "swap_ratio", "dataset", "median_f1"])

    print(df)

    if not os.path.exists("../results"):
        os.mkdir("../results")

    datasets = load_datasets()

    mol_from_seq = MolFromAminoseqTransformer(n_jobs=-1)

    for fp_name in ["ECFP", "TopologicalTorsion", "RDKit"]:
        for swap_ratio in np.arange(0.0, 1.1, 0.1):
            print(f"{fp_name} with swap ratio: {swap_ratio}")

            # results in .csv format can be compared to original paper with script in:
            # util_scripts/parse_peptidereactor_results.py
            results = []

            f1_values = []
            for dataset_name, (seqs, labels) in datasets.items():
                print(f"   dataset: {dataset_name}")
                exists = (
                    (df["fingerprint"] == fp_name)
                    & (df["swap_ratio"] == f"{swap_ratio:.2f}")
                    & (df["dataset"] == dataset_name)
                ).any()

                if exists:
                    print("   record already exists! Continuing...")
                    continue

                print("   transforming unshuffled molecules dataset")
                mols = mol_from_seq.transform(seqs)
                mols = np.array(mols)

                print("   transforming shuffled molecules dataset")
                seqs_shuffled = mutate_aminosequences(seqs, swap_ratio)
                mols_shuffled = mol_from_seq.transform(seqs_shuffled)
                mols_shuffled = np.array(mols_shuffled)

                print("   computing repeated kfold score")
                f1 = get_repeated_kfold_score(mols, mols_shuffled, labels, fp_name)
                f1_values.append(f1)

                df.loc[len(df)] = {
                    "fingerprint": fp_name,
                    "swap_ratio": f"{swap_ratio:.2f}",
                    "dataset": dataset_name,
                    "median_f1": f1,
                }
                df.to_csv(
                    "../results/peptidereactor_shuffling_results.csv", index=False
                )

                results.append({"Dataset": dataset_name, "Encoding": fp_name, "F1": f1})
                print(f"{dataset_name}\t{f1}")

            f1 = np.mean(f1_values)
            print(f"{fp_name} average F1: {f1}")
            print()

            tuned_df = pd.DataFrame.from_records(results)
            filepath = "../results/peptidereactor_tuned.csv"
            with open(filepath, "a+") as file:
                header = not os.path.exists(filepath)
                tuned_df.to_csv(file, index=False, header=header)
