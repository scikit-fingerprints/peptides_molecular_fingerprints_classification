import warnings

import numpy as np
from rdkit.Chem import Mol, MolFromSequence
from skfp.metrics import (
    extract_pos_proba,
    multioutput_auprc_score,
    multioutput_mean_absolute_error,
)
from skfp.preprocessing import MolFromAminoseqTransformer
from sklearn.pipeline import Pipeline, make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer

from common_utils import get_lightgbm
from data_loading.lrgb import load_lrgb_dataset
from main_classification_fingerprints.utils import get_fp_by_name


def filter_valid_seqs(
    seqs: list[str], labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    seqs = np.array(seqs)
    valid_idxs = []
    for idx, seq in enumerate(seqs):
        try:
            mol = MolFromSequence(seq)
            if mol:
                valid_idxs.append(idx)
        except:
            pass

    seqs = seqs[valid_idxs]
    labels = labels[valid_idxs]
    return seqs, labels


def train_fp_binary_with_seq_length_model(
    fp_name: str,
    seqs_train: np.ndarray,
    y_train: np.ndarray,
    task: str = "classification",
    random_state: int = 0,
) -> Pipeline:
    seq_length = FunctionTransformer(
        func=lambda X: np.array([len(seq) for seq in X]).reshape(-1, 1)
    )
    mol_from_seq = MolFromAminoseqTransformer(n_jobs=-1)
    fp_obj = get_fp_by_name(fp_name, count=False)

    clf = get_lightgbm(task, y_train, random_state)

    featurizer = make_union(seq_length, make_pipeline(mol_from_seq, fp_obj))
    pipeline = make_pipeline(featurizer, clf)
    pipeline.fit(seqs_train, y_train)

    return pipeline


def evaluate(model, mols_test: list[Mol], y_test: np.ndarray, task: str) -> float:
    if task == "classification":
        y_pred_proba = model.predict_proba(mols_test)
        y_pred_proba = extract_pos_proba(y_pred_proba)
        return multioutput_auprc_score(y_test, y_pred_proba)
    else:
        y_pred = model.predict(mols_test)
        return multioutput_mean_absolute_error(y_test, y_pred)


if __name__ == "__main__":
    # turn off unnecessary scikit-learn and LightGBM warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    for fp_name in ["ECFP", "TopologicalTorsion", "RDKit"]:
        print(fp_name)

        seqs_train, seqs_test, y_train, y_test = load_lrgb_dataset(
            "Peptides-func", return_type="aminoseq"
        )
        seqs_train, y_train = filter_valid_seqs(seqs_train, y_train)
        seqs_test, y_test = filter_valid_seqs(seqs_test, y_test)
        task = "classification"
        model = train_fp_binary_with_seq_length_model(
            fp_name, seqs_train, y_train, task
        )
        auprc = evaluate(model, seqs_test, y_test, task)
        print(f"\tPeptides-func AUPRC {auprc:.4f}")

        seqs_train, seqs_test, y_train, y_test = load_lrgb_dataset(
            "Peptides-struct", return_type="aminoseq"
        )
        seqs_train, y_train = filter_valid_seqs(seqs_train, y_train)
        seqs_test, y_test = filter_valid_seqs(seqs_test, y_test)
        task = "regression"
        model = train_fp_binary_with_seq_length_model(
            fp_name, seqs_train, y_train, task
        )
        mae = evaluate(model, seqs_test, y_test, task)
        print(f"\tPeptides-struct MAE {mae:.4f}")
