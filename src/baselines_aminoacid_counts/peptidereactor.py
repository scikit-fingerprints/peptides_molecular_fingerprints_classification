import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from tqdm import tqdm

from data_loading.peptidereactor import load_peptidereactor_datasets


def get_repeated_kfold_score(seqs: np.array, y: np.array) -> float:
    f1_values = []

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    for train_idxs, test_idxs in tqdm(cv.split(seqs, y), total=50):
        y_train = y[train_idxs]
        y_test = y[test_idxs]

        # this paper uses RF with 100 trees for all encodings
        clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)

        amino_acid_counter = CountVectorizer(
            analyzer="char", ngram_range=(1, 2), dtype=np.float32
        )
        X = amino_acid_counter.fit_transform(seqs)

        X_train = X[train_idxs]
        X_test = X[test_idxs]

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        f1 = f1_score(y_test, y_pred)
        f1_values.append(f1)

    # PeptideReactor reports median metric over 50 measured test values
    median_f1 = np.median(f1_values)
    return median_f1


if __name__ == "__main__":
    results_dir = Path("..", "..", "results", "peptidereactor")
    results_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_peptidereactor_datasets()

    # results in .csv format can be compared to original paper with script in:
    # util_scripts/parse_peptidereactor_results.py
    results = []

    f1_values = []
    for dataset_name, (seqs, labels) in datasets.items():
        f1 = get_repeated_kfold_score(seqs, labels)
        f1_values.append(f1)

        results.append(
            {"Dataset": dataset_name, "Encoding": "aminoacid_count", "F1": f1}
        )
        print(f"{dataset_name}\t{f1}")

    f1 = np.mean(f1_values)
    print(f"Average F1: {f1}")

    df = pd.DataFrame.from_records(results)
    filepath = results_dir / "peptidereactor_aminoacid_counts.csv"
    with open(filepath, "a+") as file:
        header = not os.path.exists(filepath)
        df.to_csv(file, index=False, header=header)
