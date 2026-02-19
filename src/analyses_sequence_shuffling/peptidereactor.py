from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from skfp.preprocessing import MolFromAminoseqTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from tqdm import tqdm

from analyses_sequence_shuffling.utils import (
    does_experiment_exist,
    get_avg_per_swap_ratio,
    shuffle_aminoseqs,
)
from baselines_esm.utils import get_esm_embedder
from data_loading.peptidereactor import load_peptidereactor_datasets
from main_classification_fingerprints.utils import get_fp_by_name


def run_peptidereactor_shuffling_experiment(
    output_file: Path,
    shuffle_test: bool = False,
    model_type: Literal["ECFP", "aminoacid_counts", "ESM"] = "ECFP",
) -> None:
    # use existing results to avoid recomputing experiments
    try:
        df = pd.read_csv(output_file)
    except FileNotFoundError:
        df = pd.DataFrame(columns=["dataset_name", "shuffle_test", "swap_ratio", "F1"])

    datasets = load_peptidereactor_datasets()

    for swap_ratio in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        print(f"Experiment swap ratio {swap_ratio}")

        for dataset_name, (seqs, labels) in datasets.items():
            print(f"\tDataset {dataset_name}")

            if does_experiment_exist(df, shuffle_test, swap_ratio, dataset_name):
                print("\tResult found, skipping")
                continue

            f1 = get_repeated_kfold_score(seqs, labels, swap_ratio, shuffle_test)

            result = {
                "dataset_name": dataset_name,
                "shuffle_test": shuffle_test,
                "swap_ratio": swap_ratio,
                "model_type": model_type,
                "F1": f1,
            }
            result = pd.DataFrame([result])
            df = pd.concat([df, result], ignore_index=True)
            df.to_csv(output_file, index=False)


def get_repeated_kfold_score(
    seqs: list[str],
    y: np.ndarray,
    swap_ratio: float,
    shuffle_test: bool,
) -> float:
    f1_values = []

    seqs = np.array(seqs)

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    for train_idxs, test_idxs in tqdm(cv.split(seqs, y), total=50):
        y_train = y[train_idxs]
        y_test = y[test_idxs]

        seqs_train = seqs[train_idxs]
        seqs_test = seqs[test_idxs]

        seqs_train = shuffle_aminoseqs(seqs_train, swap_ratio)
        if shuffle_test:
            seqs_test = shuffle_aminoseqs(seqs_test, swap_ratio)

        f1 = evaluate_shuffled_seqs_experiment(seqs_train, seqs_test, y_train, y_test)
        f1_values.append(f1)

    # PeptideReactor reports median metric over 50 measured test values
    median_f1 = np.median(f1_values)
    return median_f1


def evaluate_shuffled_seqs_experiment(
    seqs_train: np.ndarray,
    seqs_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> float:
    # this paper uses RF with 100 trees for all encodings
    clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)

    if model_type == "ECFP":
        mol_from_seq = MolFromAminoseqTransformer(valid_only=True, n_jobs=-1)
        mols_train, y_train = mol_from_seq.transform_x_y(seqs_train, y_train)
        mols_test, y_test = mol_from_seq.transform_x_y(seqs_test, y_test)

        fp_obj, _ = get_fp_by_name("ECFP")
        model = Pipeline([("embedder", fp_obj), ("clf", clf)])
        model.fit(mols_train, y_train)
        y_pred = model.predict(mols_test)
    else:
        if model_type == "aminoacid_counts":
            embedder = CountVectorizer(
                analyzer="char", ngram_range=(1, 2), dtype=np.float32
            )
        else:
            embedder = get_esm_embedder()

        model = Pipeline([("embedder", embedder), ("clf", clf)])
        model.fit(seqs_train, y_train)
        y_pred = model.predict(seqs_test)

    return f1_score(y_test, y_pred)


if __name__ == "__main__":
    for model_type in [
        "ECFP",
        "aminoacid_counts",
        "ESM",
    ]:
        results_dir = Path("..", "..", "results", "shuffling")
        results_dir.mkdir(exist_ok=True)
        output_file = results_dir / f"peptidereactor_{model_type}.csv"

        print(model_type)
        print("Experiment without test set shuffling")
        run_peptidereactor_shuffling_experiment(
            output_file=output_file, shuffle_test=False, model_type=model_type
        )
        print()
        print("Experiment with test set shuffling")
        run_peptidereactor_shuffling_experiment(
            output_file=output_file, shuffle_test=True, model_type=model_type
        )
        print()

        df = pd.read_csv(output_file)
        df = get_avg_per_swap_ratio(df, model_type, metric="F1")
        df.to_csv(output_file, index=False)
