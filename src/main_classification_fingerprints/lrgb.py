import numpy as np
from rdkit.Chem import Mol
from skfp.metrics import (
    extract_pos_proba,
    multioutput_auprc_score,
    multioutput_mean_absolute_error,
)

from data_loading.lrgb import load_lrgb_dataset
from main_classification_fingerprints.utils import train_fp_model


def evaluate(model, mols_test: list[Mol], y_test: np.ndarray, task: str) -> float:
    if task == "classification":
        y_pred_proba = model.predict_proba(mols_test)
        y_pred_proba = extract_pos_proba(y_pred_proba)
        return multioutput_auprc_score(y_test, y_pred_proba)
    else:
        y_pred = model.predict(mols_test)
        return multioutput_mean_absolute_error(y_test, y_pred)


if __name__ == "__main__":
    count_fp = True

    for fp_name in ["ECFP", "TopologicalTorsion", "RDKit"]:
        print(fp_name)

        mols_train, mols_test, y_train, y_test = load_lrgb_dataset("Peptides-func")
        task = "classification"
        model = train_fp_model(fp_name, mols_train, y_train, task, count_fp=count_fp)
        auprc = evaluate(model, mols_test, y_test, task)
        print(f"\tPeptides-func AUPRC {auprc:.4f}")

        mols_train, mols_test, y_train, y_test = load_lrgb_dataset("Peptides-struct")
        task = "regression"
        model = train_fp_model(fp_name, mols_train, y_train, task, count_fp=count_fp)
        mae = evaluate(model, mols_test, y_test, task)
        print(f"\tPeptides-struct MAE {mae:.4f}")
