import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from baselines_aminoacid_counts.utils import train_amino_acid_count_model
from data_loading.ampbenchmark import load_5_reps_ampbenchmark_dataset, load_test_data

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


def get_prediction_probas(
    train_data: list[tuple[np.ndarray, np.ndarray]],
    test_seqs: list[np.ndarray],
) -> np.ndarray:
    probas = []
    for i, ((seqs_train, y_train), seqs_test) in enumerate(
        zip(train_data, test_seqs, strict=False)
    ):
        print(f"    rep{i + 1}")
        model = train_amino_acid_count_model(seqs_train, y_train)
        y_pred_proba = model.predict_proba(seqs_test)[:, 1]
        probas.append(y_pred_proba)

    return np.concatenate(probas)


if __name__ == "__main__":
    RESULTS_DIR_PATH.mkdir(exist_ok=True, parents=True)

    # turn off unnecessary scikit-learn and LightGBM warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    test_data, test_labels, test_ids = load_test_data(return_sequences=True)

    df = None
    for method in AMPBENCHMARK_SAMPLING_METHODS:
        print(method)

        train_data = load_5_reps_ampbenchmark_dataset(method)
        y_pred_proba = get_prediction_probas(train_data, test_data)

        new_rows = pd.DataFrame(
            {
                "ID": test_ids,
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
