import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from rdkit.Chem import Mol
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
from sklearn.pipeline import Pipeline


def get_lightgbm(
    task: str, y_train: np.ndarray, random_state: int = 0
) -> LGBMClassifier | LGBMRegressor | MultiOutputClassifier | MultiOutputRegressor:
    num_tasks = 1 if y_train.ndim == 1 else y_train.shape[1]
    if task not in {"classification", "regression"}:
        raise ValueError(f"task {task} not recognized")

    if task == "classification":
        model = LGBMClassifier(
            n_estimators=500,
            is_unbalance=True,
            importance_type="gain",
            n_jobs=-1,
            random_state=random_state,
            verbose=-1,
        )
        if num_tasks > 1:
            model = MultiOutputClassifier(model)
    elif task == "regression":
        model = LGBMRegressor(
            n_estimators=500,
            objective="mae",
            importance_type="gain",
            n_jobs=-1,
            random_state=random_state,
            verbose=-1,
        )
        if num_tasks > 1:
            model = MultiOutputRegressor(model)
    else:
        raise ValueError(f"task {task} not recognized")

    return model


def evaluate(
    model: Pipeline, mols_test: list[Mol] | list[str], y_test: np.ndarray
) -> dict[str, float]:
    y_pred_proba = model.predict_proba(mols_test)[:, 1]
    y_pred = model.predict(mols_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "specificity": recall_score(y_test, y_pred, pos_label=0),
        "precision": precision_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "MCC": matthews_corrcoef(y_test, y_pred),
        "AUROC": roc_auc_score(y_test, y_pred_proba),
    }


def print_df_with_tabs(df: pd.DataFrame, line_beginning: str = "") -> None:
    print(line_beginning, "\t".join(df.columns), sep="")
    for _, row in df.iterrows():
        row = [str(value) for value in row]
        print(line_beginning, "\t".join(row), sep="")
