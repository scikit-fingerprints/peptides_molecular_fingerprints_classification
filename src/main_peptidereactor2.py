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

from common import get_fp_by_name, load_aminoseqs_from_file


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


def get_repeated_kfold_score(mols: np.array, y: np.array, fp_name: str) -> float:
    fp_cls, fp_params_grid = get_fp_by_name(fp_name)

    f1_values = []

    cached_fp_values = {}
    for fp_params in ParameterGrid(fp_params_grid):
        fp = fp_cls.set_params(**fp_params)
        X = fp.transform(mols)
        cached_fp_values[tuple(fp_params.items())] = X

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    for train_idxs, test_idxs in tqdm(cv.split(mols, y), total=50):
        y_train = y[train_idxs]
        y_test = y[test_idxs]

        # this paper uses RF with 100 trees for all encodings
        clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)

        best_params = tune_fingerprint(
            cached_fp_values, fp_params_grid, train_idxs, clf, y_train
        )

        X = cached_fp_values[tuple(best_params.items())]
        X_train = X[train_idxs]
        X_test = X[test_idxs]

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        f1 = f1_score(y_test, y_pred)
        f1_values.append(f1)

    # PeptideReactor reports median metric over 50 measured test values
    median_f1 = np.median(f1_values)
    return median_f1


def tune_fingerprint(
    cached_fp_values: dict,
    fp_params_grid: dict,
    train_idxs: np.ndarray,
    clf: RandomForestClassifier,
    y_train: np.ndarray,
) -> dict:
    best_score = -np.inf
    best_params = None
    for fp_params in ParameterGrid(fp_params_grid):
        X = cached_fp_values[tuple(fp_params.items())]
        X_train = X[train_idxs]
        mcc_values = cross_val_score(
            clf,
            X_train,
            y_train,
            scoring=make_scorer(matthews_corrcoef),
            cv=5,
        )
        mcc = np.mean(mcc_values)
        if mcc > best_score:
            best_score = mcc
            best_params = fp_params

    return best_params


if __name__ == "__main__":
    if not os.path.exists("../results"):
        os.mkdir("../results")

    datasets = load_datasets()

    mol_from_seq = MolFromAminoseqTransformer(n_jobs=-1)

    for fp_name in ["ECFP", "TopologicalTorsion", "RDKit"]:
        print(fp_name)

        # results in .csv format can be compared to original paper with script in:
        # util_scripts/parse_peptidereactor_results.py
        results = []

        f1_values = []
        for dataset_name, (seqs, labels) in datasets.items():
            mols = mol_from_seq.transform(seqs)
            mols = np.array(mols)

            f1 = get_repeated_kfold_score(mols, labels, fp_name)
            f1_values.append(f1)

            results.append({"Dataset": dataset_name, "Encoding": fp_name, "F1": f1})
            print(f"{dataset_name}\t{f1}")

        f1 = np.mean(f1_values)
        print(f"{fp_name} average F1: {f1}")
        print()

        df = pd.DataFrame.from_records(results)
        filepath = "../results/peptidereactor_tuned.csv"
        with open(filepath, "a+") as file:
            header = not os.path.exists(filepath)
            df.to_csv(file, index=False, header=header)
