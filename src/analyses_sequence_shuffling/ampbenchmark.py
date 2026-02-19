import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from skfp.preprocessing import MolFromAminoseqTransformer

from analyses_sequence_shuffling.utils import shuffle_aminoseqs
from baselines_aminoacid_counts.utils import train_amino_acid_count_model
from baselines_esm.utils import train_esm_model
from data_loading.ampbenchmark import load_5_reps_ampbenchmark_dataset, load_test_data
from main_classification_fingerprints.utils import train_fp_model

AMPBENCHMARK_SAMPLING_METHODS = [
    "Gabere&Noble",
    "dbAMP",
    "CS-AMPPred",
    "Wang-et-al",
    "Witten&Witten",
    "AMAP",
    "ampir-mature",
    "iAMP-2L",
    "AmpGram",
    "AMPScannerV2",
    "AMPlify",
]


def get_prediction_probas(
    train_data: list[tuple[np.ndarray, np.ndarray]],
    test_seqs: list[np.ndarray],
    model_type: str,
) -> np.ndarray:
    probas = []
    for i, ((seqs_train, y_train), seqs_test) in enumerate(
        zip(train_data, test_seqs, strict=False)
    ):
        print(f"    rep{i + 1}")
        if model_type == "ECFP":
            mol_from_seq = MolFromAminoseqTransformer(valid_only=True, n_jobs=-1)
            mols_train, y_train = mol_from_seq.transform_x_y(seqs_train, y_train)
            mols_test = mol_from_seq.transform(seqs_test)
            model = train_fp_model("ECFP", mols_train, y_train)
            y_pred_proba = model.predict_proba(mols_test)[:, 1]
        else:
            if model_type == "aminoacid_counts":
                model = train_amino_acid_count_model(seqs_train, y_train)
            else:
                model = train_esm_model(seqs_train, y_train)

            y_pred_proba = model.predict_proba(seqs_test)[:, 1]

        probas.append(y_pred_proba)

    return np.concatenate(probas)


def run_ampbenchmark_shuffling_experiment(
    shuffle_test: bool = False,
    model_type: Literal["ECFP", "aminoacid_counts", "ESM"] = "ECFP",
) -> None:
    results_dir = Path("..", "..", "results", "shuffling", "ampbenchmark")
    results_dir.mkdir(exist_ok=True)
    output_file = results_dir / f"{model_type}.parquet"

    # use existing results to avoid recomputing experiments
    try:
        df = pd.read_parquet(output_file)
    except FileNotFoundError:
        df = pd.DataFrame(
            columns=[
                "ID",
                "shuffle_test",
                "swap_ratio",
                "model_type",
                "training_sampling",
                "AMP_probability",
            ]
        )

    # turn off unnecessary scikit-learn and LightGBM warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    test_data, test_labels, test_ids = load_test_data(return_sequences=True)

    for swap_ratio in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        print(f"Experiment swap ratio {swap_ratio}")

        if shuffle_test:
            test_data_shuffled = [
                shuffle_aminoseqs(test_seqs, swap_ratio) for test_seqs in test_data
            ]

        for sampling_method in AMPBENCHMARK_SAMPLING_METHODS:
            print(sampling_method)

            if does_experiment_exist(df, shuffle_test, swap_ratio, sampling_method):
                print("\tResult found, skipping")
                continue

            train_data = load_5_reps_ampbenchmark_dataset(sampling_method)
            train_data_shuffled = []
            for train_seqs, train_labels in train_data:
                seqs_shuffled = shuffle_aminoseqs(train_seqs, swap_ratio)
                train_data_shuffled.append((seqs_shuffled, train_labels))

            if shuffle_test:
                y_pred_proba = get_prediction_probas(
                    train_data, test_data_shuffled, model_type
                )
            else:
                y_pred_proba = get_prediction_probas(train_data, test_data, model_type)

            result = pd.DataFrame(
                {
                    "ID": test_ids,
                    "shuffle_test": shuffle_test,
                    "swap_ratio": swap_ratio,
                    "model_type": model_type,
                    "training_sampling": sampling_method,
                    "AMP_probability": y_pred_proba,
                }
            )
            result["AMP_probability"] = result["AMP_probability"].round(4)

            df = pd.concat([df, result], ignore_index=True)
            df.to_parquet(output_file)


def does_experiment_exist(
    df: pd.DataFrame, shuffle_test: bool, swap_ratio: float, sampling_method: str
) -> bool:
    return (
        (df["shuffle_test"] == shuffle_test)
        & (df["swap_ratio"] == swap_ratio)
        & (df["training_sampling"] == sampling_method)
    ).any()


if __name__ == "__main__":
    for model_type in [
        "ECFP",
        "aminoacid_counts",
        "ESM",
    ]:
        print(model_type)
        print("Experiment without test set shuffling")
        run_ampbenchmark_shuffling_experiment(shuffle_test=False, model_type=model_type)
        print()
        print("Experiment with test set shuffling")
        run_ampbenchmark_shuffling_experiment(shuffle_test=True, model_type=model_type)
        print()
