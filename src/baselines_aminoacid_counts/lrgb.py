import numpy as np
from skfp.metrics import (
    extract_pos_proba,
    multioutput_auprc_score,
    multioutput_mean_absolute_error,
)

from baselines_aminoacid_counts.utils import train_amino_acid_count_model
from data_loading.lrgb import load_lrgb_dataset


def evaluate(model, seqs_test: list[str], y_test: np.ndarray, task: str) -> float:
    if task == "classification":
        y_pred_proba = model.predict_proba(seqs_test)
        y_pred_proba = extract_pos_proba(y_pred_proba)
        return multioutput_auprc_score(y_test, y_pred_proba)
    else:
        y_pred = model.predict(seqs_test)
        return multioutput_mean_absolute_error(y_test, y_pred)


if __name__ == "__main__":
    seqs_train, seqs_test, y_train, y_test = load_lrgb_dataset(
        "Peptides-func", return_type="aminoseq"
    )

    model = train_amino_acid_count_model(seqs_train, y_train)
    auprc = evaluate(model, seqs_test, y_test, task="classification")
    print(f"\tPeptides-func AUPRC {auprc:.4f}")

    seqs_train, seqs_test, y_train, y_test = load_lrgb_dataset(
        "Peptides-struct", return_type="aminoseq"
    )
    task = "regression"
    model = train_amino_acid_count_model(seqs_train, y_train, task)
    mae = evaluate(model, seqs_test, y_test, task)
    print(f"\tPeptides-struct MAE {mae:.4f}")
