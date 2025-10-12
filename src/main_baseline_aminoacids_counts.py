import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
from tqdm import tqdm

from src.appendix_xu_amp import load_dataset as load_xu_amp_dataset
from src.common import evaluate, get_lightgbm, print_df_with_tabs
from src.main_ampbenchmark import (
    SUBMISSION_DIR_PATH,
    AMPBENCHMARK_SAMPLING_METHODS,
    load_from_file,
    DATASETS_DIR as AMPBENCHMARK_DATASETS_DIR,
    get_prediction_probas as get_ampbenchmark_prediction_probas,
)
from src.main_autopeptideml import load_datasets as load_autopeptideml_datasets
from src.main_bert_amp_benchmark import (
    load_datasets as load_bert_amp_datasets,
    BERT_AMP_BENCHMARK_DATASET_NAMES,
)
from src.main_peptidereactor import load_datasets as load_peptidereactor_datasets
from src.main_unidl4biopep import load_datasets as load_unidl4biopep_datasets


def train_amino_acid_counts_model(
    seqs_train: list[str],
    y_train: np.ndarray,
    task: str = "classification",
    random_state: int = 0,
) -> Pipeline:
    # 1- and 2-grams most closely follow molecular fingerprints behavior for fair comparison
    amino_acid_counter = CountVectorizer(
        analyzer="char", ngram_range=(1, 2), dtype=np.float32
    )
    clf = get_lightgbm(task, y_train, random_state)
    pipeline = Pipeline([("counter", amino_acid_counter), ("clf", clf)])

    pipeline.fit(seqs_train, y_train)
    return pipeline


def evaluate_ampbenchmark() -> None:
    SUBMISSION_DIR_PATH.mkdir(exist_ok=True, parents=True)

    # turn off unnecessary scikit-learn warnings
    warnings.filterwarnings("ignore", category=FutureWarning)

    # Precompute test data fingerprints
    # Avoid storing molecule objects
    test_aminoacid_counts, all_labels, all_ids = load_ampbenchmark_test_data()

    df = None
    for method in AMPBENCHMARK_SAMPLING_METHODS:
        print(f"    {method}")

        # Load data
        train_aminoacid_counts = load_5_reps_ampbenchmark_dataset(method)

        # Compute probas for storing in .csv submission
        # Predictions are only for printing scores
        probas, predictions = get_ampbenchmark_prediction_probas(
            train_aminoacid_counts, test_aminoacid_counts
        )

        # Print scores
        # those will not be saved in the csv files
        accuracy = accuracy_score(all_labels, predictions)
        auroc = roc_auc_score(all_labels, probas)
        mcc = matthews_corrcoef(all_labels, predictions)
        print(f"        accuracy: {accuracy:.2f}")
        print(f"        AUROC   : {auroc:.2f}")
        print(f"        MCC     : {mcc:.2f}")

        # Append new dataframe rows to the already existing ones
        new_rows = pd.DataFrame(
            {
                "ID": all_ids,
                "training_sampling": method,
                "AMP_probability": probas,
            }
        )
        new_rows["AMP_probability"] = new_rows["AMP_probability"].round(4)

        if df is not None:
            df = pd.concat([df, new_rows], ignore_index=True)
        else:
            df = new_rows

    df.to_csv(
        SUBMISSION_DIR_PATH / f"aminoacid_counts.csv",
        index=False,
        quotechar='"',
        quoting=2,
    )


def load_ampbenchmark_test_data():
    indices, aminoseqs, labels = load_from_file(
        Path("..", "data", "AMPBenchmark", "AMPBenchmark_public.fasta")
    )

    amino_acid_counter = CountVectorizer(
        analyzer="char", ngram_range=(1, 2), dtype=np.float32
    )
    amino_acid_counter.fit(aminoseqs)
    molecules = amino_acid_counter.transform(aminoseqs)

    print("Spliting molecules into 5 parts (reps)")
    new_test_data, id_check = [], []
    for i in range(1, 6):
        idx = pd.Series(indices).str.contains(f"rep{i}").values
        id_check.append(indices[idx])
        new_test_data.append(molecules[idx])

    test_data = new_test_data

    return test_data, labels, indices


def load_5_reps_ampbenchmark_dataset(
    method: str,
) -> list[tuple[np.ndarray, np.ndarray]]:
    reps = []
    print("    loading training data")
    for i in range(1, 6):
        file_name = f"Training_data_sampling_method={method}_rep{i}.fasta"
        _, aminoseqs, classes = load_from_file(AMPBENCHMARK_DATASETS_DIR / file_name)

        amino_acid_counter = CountVectorizer(
            analyzer="char", ngram_range=(1, 2), dtype=np.float32
        )
        amino_acid_counter.fit(aminoseqs)
        features = amino_acid_counter.transform(aminoseqs)

        reps.append((features, classes))

    return reps


def evaluate_autopeptideml() -> None:
    datasets = load_autopeptideml_datasets()

    all_metrics = []
    for dataset_name, (seqs_train, seqs_test, y_train, y_test) in tqdm(
        datasets.items()
    ):
        model = train_amino_acid_counts_model(seqs_train, y_train)
        metrics = evaluate(model, seqs_test, y_test)
        all_metrics.append(metrics)

    print("Overall metrics:")
    all_metrics = pd.DataFrame(all_metrics)
    for name in all_metrics:
        mean = all_metrics[name].mean()
        std = all_metrics[name].std()
        print(f"{name}: {mean:.3f} +- {std:.3f}")


def evaluate_bert_amp_benchmark() -> None:
    datasets = load_bert_amp_datasets()

    metrics_names = ["recall", "precision", "AUROC", "F1"]

    results = []
    for current_dataset_name in tqdm(BERT_AMP_BENCHMARK_DATASET_NAMES):
        seqs_train, seqs_test, y_train, y_test = datasets[current_dataset_name]

        model = train_amino_acid_counts_model(seqs_train, y_train)
        metrics = evaluate(model, seqs_test, y_test)

        result = {name: metrics[name] for name in metrics_names}
        result["dataset_name"] = current_dataset_name
        results.append(result)

    results = pd.DataFrame(results)
    results[metrics_names] = results[metrics_names].round(3)
    results = results[["dataset_name"] + metrics_names]
    print_df_with_tabs(results)
    print("\n")


def get_repeated_kfold_score(seqs: list[str], y: np.array) -> float:
    seqs = np.array(seqs)
    f1_values = []

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    for i, (train_index, test_index) in enumerate(cv.split(seqs, y)):
        seqs_train = seqs[train_index]
        seqs_test = seqs[test_index]
        y_train = y[train_index]
        y_test = y[test_index]

        amino_acid_counter = CountVectorizer(
            analyzer="char", ngram_range=(1, 1), dtype=np.float32
        )

        # this paper uses RF with 100 trees for all encodings
        clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)

        pipeline = Pipeline([("counter", amino_acid_counter), ("clf", clf)])
        pipeline.fit(seqs_train, y_train)

        y_pred = pipeline.predict(seqs_test)

        f1 = f1_score(y_test, y_pred)
        f1_values.append(f1)

    # PeptideReactor reports median metric over 50 measured test values
    median_f1 = np.median(f1_values)
    return median_f1


def evaluate_peptidereactor() -> None:
    datasets = load_peptidereactor_datasets()

    # results in .csv format can be compared to original paper with script in:
    # util_scripts/parse_peptidereactor_results.py
    results = []

    f1_values = []
    for dataset_name, (seqs, labels) in tqdm(datasets.items()):
        f1 = get_repeated_kfold_score(seqs, labels)
        f1_values.append(f1)

        results.append(
            {"Dataset": dataset_name, "Encoding": "amino_acid_counts", "F1": f1}
        )

    f1 = np.mean(f1_values)
    print(f"Amino acid counts average F1: {f1}")
    print("\n")

    df = pd.DataFrame.from_records(results)

    os.makedirs("../results", exist_ok=True)
    df.to_csv("../results/peptidereactor_aminoacids_counts.csv", index=False)


def evaluate_unicl4biopep() -> None:
    datasets = load_unidl4biopep_datasets()

    metrics_names = [
        "accuracy",
        "balanced_accuracy",
        "recall",
        "specificity",
        "MCC",
        "AUROC",
    ]

    results = []
    for dataset_name, (seqs_train, seqs_test, y_train, y_test) in tqdm(datasets):
        model = train_amino_acid_counts_model(seqs_train, y_train)
        metrics = evaluate(model, seqs_test, y_test)

        result = {name: metrics[name] for name in metrics_names}
        result["dataset_name"] = dataset_name
        results.append(result)

    results = pd.DataFrame(results)
    results[metrics_names] = results[metrics_names].round(3)
    results = results[["dataset_name"] + metrics_names]
    print_df_with_tabs(results)
    print("\n")


def evaluate_xu_amp() -> None:
    seqs_train, seqs_test, y_train, y_test = load_xu_amp_dataset(return_sequences=True)

    model = train_amino_acid_counts_model(seqs_train, y_train)
    metrics = evaluate(model, seqs_test, y_test)

    metrics_names = ["accuracy", "AUROC", "F1", "MCC", "recall", "specificity"]
    for metric_name in metrics_names:
        metric_value = metrics[metric_name]
        print(f"{metric_name}: {metric_value:.3f}")
    print("\n")


if __name__ == "__main__":
    print("AutoPeptideML")
    # evaluate_autopeptideml()
    print()

    print("BERT AMP benchmark")
    # evaluate_bert_amp_benchmark()
    print()

    print("AMPBenchmark")
    evaluate_ampbenchmark()
    print()

    print("PeptideReactor")
    # evaluate_peptidereactor()
    print()

    print("UniDL4BioPep")
    # evaluate_unicl4biopep()
    print()

    print("XuAMP")
    # evaluate_xu_amp()
    print()
