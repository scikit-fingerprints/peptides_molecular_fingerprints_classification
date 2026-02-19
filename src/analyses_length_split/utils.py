import numpy as np
import pandas as pd
from skfp.metrics import extract_pos_proba, multioutput_matthews_corr_coef
from skfp.preprocessing import MolFromAminoseqTransformer
from sklearn.metrics import matthews_corrcoef

from baselines_aminoacid_counts.utils import train_amino_acid_count_model
from baselines_esm.utils import train_esm_model
from main_classification_fingerprints.utils import train_fp_model


def get_length_splits_idxs(seqs: np.ndarray) -> np.ndarray:
    # 5 folds by length distribution: 0-20%, 20-40%, 40-60%, 60-80%, 80-100%
    lengths = np.array([len(s) for s in seqs])
    order = np.argsort(lengths)
    folds = np.array_split(order, 5)
    return folds


def evaluate_length_split_experiment(
    seqs_train: np.ndarray | list[str],
    seqs_test: np.ndarray | list[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
    fold_idx: int,
    dataset_name: str,
    model_type: str,
) -> pd.DataFrame:
    mol_from_seq = MolFromAminoseqTransformer(valid_only=True, n_jobs=-1)

    if model_type == "ECFP":
        mols_train, y_train = mol_from_seq.transform_x_y(seqs_train, y_train)
        mols_test, y_test = mol_from_seq.transform_x_y(seqs_test, y_test)
        model = train_fp_model("ECFP", mols_train, y_train)
        y_pred = model.predict(mols_test)
    else:
        if model_type == "aminoacid_counts":
            model = train_amino_acid_count_model(seqs_train, y_train)
        else:
            model = train_esm_model(seqs_train, y_train)

        y_pred = model.predict(seqs_test)

    mcc = multioutput_matthews_corr_coef(y_test, y_pred)

    result = {
        "dataset_name": dataset_name,
        "fold_idx": fold_idx,
        "y_pos_perc": y_test.mean(),
        "model_type": model_type,
        "MCC": mcc,
    }

    result = pd.DataFrame([result])
    return result


def does_experiment_exist(
    df: pd.DataFrame,
    fold_idx: int,
    dataset_name: str | None = None,
) -> bool:
    if dataset_name is not None:
        subset = (df["dataset_name"] == dataset_name) & (df["fold_idx"] == fold_idx)
    else:
        subset = df["fold_idx"] == fold_idx

    return subset.any()
