import warnings

import numpy as np
from rdkit.Chem import Mol
from skfp.bases import BaseFingerprintTransformer
from skfp.fingerprints import (
    ECFPFingerprint,
    RDKitFingerprint,
    TopologicalTorsionFingerprint,
)
from sklearn.pipeline import Pipeline

from common_utils import get_lightgbm


def train_fp_model(
    fp_name: str,
    mols_train: list[Mol],
    y_train: np.ndarray,
    task: str = "classification",
    random_state: int = 0,
    count_fp: bool = True,
) -> Pipeline:
    # turn off unnecessary scikit-learn and LightGBM warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    fp_obj = get_fp_by_name(fp_name, count=count_fp)
    clf = get_lightgbm(task, y_train, random_state)
    pipeline = Pipeline([("fp", fp_obj), ("clf", clf)])

    pipeline.fit(mols_train, y_train)
    return pipeline


def get_fp_by_name(
    fp_name: str,
    count: bool = True,
    sparse: bool = False,
    return_hyperparams_grid: bool = False,
) -> BaseFingerprintTransformer | tuple[BaseFingerprintTransformer, dict]:
    if fp_name == "ECFP":
        fp_cls = ECFPFingerprint(count=count, n_jobs=-1, sparse=sparse)
        params_grid = {"radius": [2, 3, 4]}
    elif fp_name == "TopologicalTorsion":
        fp_cls = TopologicalTorsionFingerprint(
            count=count, count_simulation=False, n_jobs=-1, sparse=sparse
        )
        params_grid = {"torsion_atom_count": [4, 6, 8]}
    elif fp_name == "RDKit":
        fp_cls = RDKitFingerprint(count=count, n_jobs=-1, sparse=sparse)
        params_grid = {"max_path": [7, 8, 9]}
    else:
        raise ValueError(f"fp_name {fp_name} not recognized")

    if return_hyperparams_grid:
        return fp_cls, params_grid
    else:
        return fp_cls
