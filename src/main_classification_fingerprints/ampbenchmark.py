import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from skfp.bases import BaseFingerprintTransformer
from skfp.preprocessing import MolFromAminoseqTransformer

from common_utils import get_lightgbm
from data_loading.ampbenchmark import (
    load_5_reps_ampbenchmark_dataset,
    load_test_data,
)
from main_classification_fingerprints.utils import get_fp_by_name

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
RESULTS_DIR_PATH = Path("..", "..", "results", "ampbenchmark")


def get_fps_for_data(
    data: list[tuple[np.ndarray, np.ndarray]],
    fp_transformer: BaseFingerprintTransformer,
) -> list[tuple[np.ndarray, np.ndarray]]:
    mol_from_seq = MolFromAminoseqTransformer(n_jobs=-1)
    results = []
    for seqs, labels in data:
        seqs = mol_from_seq.transform(seqs)
        seqs = fp_transformer.transform(seqs)
        results.append((seqs, labels))

    return results


def get_prediction_probas(
    train_data: list[tuple[np.ndarray, np.ndarray]],
    test_fps: list[np.ndarray],
) -> np.ndarray:
    probas = []
    for i, ((X_train, y_train), X_test) in enumerate(
        zip(train_data, test_fps, strict=False)
    ):
        print(f"    rep{i + 1}")
        clf = get_lightgbm(task="classification", y_train=y_train)
        clf.fit(X_train, y_train)
        y_pred_proba = clf.predict_proba(X_test)[:, 1]
        probas.append(y_pred_proba)

    return np.concatenate(probas)


if __name__ == "__main__":
    RESULTS_DIR_PATH.mkdir(exist_ok=True, parents=True)

    # turn off unnecessary scikit-learn and LightGBM warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    # Iterate over fingerprints first
    # Avoid multiple computations on the test set
    for fp_name in ["ECFP", "TopologicalTorsion", "RDKit"]:
        print(f"Fingerprint: {fp_name}")

        fp_obj = get_fp_by_name(fp_name)

        # Precompute test data fingerprints
        # Avoid storing molecule objects
        test_fps, all_labels, all_ids = load_test_data(fp_obj)

        df = None
        for method in AMPBENCHMARK_SAMPLING_METHODS:
            print(f"\t{method}")

            train_data = load_5_reps_ampbenchmark_dataset(method)
            train_data = get_fps_for_data(train_data, fp_obj)

            y_pred_proba = get_prediction_probas(train_data, test_fps)

            new_rows = pd.DataFrame(
                {
                    "ID": all_ids,
                    "training_sampling": method,
                    "AMP_probability": y_pred_proba,
                }
            )
            new_rows["AMP_probability"] = new_rows["AMP_probability"].round(4)

            if df is not None:
                df = pd.concat([df, new_rows], ignore_index=True)
            else:
                df = new_rows

    df.to_parquet(RESULTS_DIR_PATH / "aminoacid_counts.parquet")
