import warnings

import numpy as np
from skfp.metrics import (
    extract_pos_proba,
    multioutput_auprc_score,
    multioutput_mean_absolute_error,
)
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from tqdm import tqdm

from data_loading.lrgb import load_lrgb_dataset
from main_classification_fingerprints.utils import get_fp_by_name


def train_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    task: str,
    random_state: int = 0,
):
    # turn off unnecessary scikit-learn warnings
    warnings.filterwarnings("ignore", category=FutureWarning)

    if model_name == "RandomForest":
        if task == "classification":
            model = RandomForestClassifier(
                n_estimators=500,
                criterion="entropy",
                n_jobs=-1,
                random_state=random_state,
                class_weight="balanced",
            )
        else:
            model = RandomForestRegressor(
                n_estimators=500,
                criterion="absolute_error",
                n_jobs=-1,
                random_state=random_state,
            )
    elif model_name == "ExtraTrees":
        if task == "classification":
            model = ExtraTreesClassifier(
                n_estimators=500,
                criterion="entropy",
                n_jobs=-1,
                random_state=random_state,
                class_weight="balanced",
            )
        else:
            model = ExtraTreesRegressor(
                n_estimators=500,
                criterion="absolute_error",
                n_jobs=-1,
                random_state=random_state,
            )

    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test: np.ndarray, y_test: np.ndarray, task: str) -> float:
    if task == "classification":
        y_pred_proba = model.predict_proba(X_test)
        y_pred_proba = extract_pos_proba(y_pred_proba)
        return multioutput_auprc_score(y_test, y_pred_proba)
    else:
        y_pred = model.predict(X_test)
        return multioutput_mean_absolute_error(y_test, y_pred)


if __name__ == "__main__":
    for model_name in ["RandomForest", "ExtraTrees"]:
        print(model_name)
        for fp_name in ["ECFP", "TopologicalTorsion", "RDKit"]:
            print(fp_name)

            mols_train, mols_test, y_train, y_test = load_lrgb_dataset("Peptides-func")
            fp_obj = get_fp_by_name(fp_name)
            X_train = fp_obj.transform(mols_train)
            X_test = fp_obj.transform(mols_test)

            auprc_values = []
            for random_state in tqdm(range(10), total=10):
                task = "classification"
                model = train_model(model_name, X_train, y_train, task, random_state)
                auprc = evaluate(model, X_test, y_test, task)
                auprc_values.append(auprc)

            auprc_mean = np.mean(auprc_values)
            auprc_std = np.std(auprc_values)
            print(f"\tPeptides-func AUPRC {auprc_mean:.4f} +- {auprc_std:.4f}")

            mols_train, mols_test, y_train, y_test = load_lrgb_dataset(
                "Peptides-struct"
            )
            fp_obj = get_fp_by_name(fp_name)
            X_train = fp_obj.transform(mols_train)
            X_test = fp_obj.transform(mols_test)

            mae_values = []
            for random_state in tqdm(range(10), total=10):
                task = "regression"
                model = train_model(model_name, X_train, y_train, task, random_state)
                mae = evaluate(model, X_test, y_test, task)
                mae_values.append(mae)

            mae_mean = np.mean(mae_values)
            mae_std = np.std(mae_values)
            print(f"\tPeptides-struct MAE {mae_mean:.4f} +- {mae_std:.4f}")
