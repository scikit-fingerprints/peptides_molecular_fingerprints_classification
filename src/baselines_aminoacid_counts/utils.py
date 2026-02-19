import warnings

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline

from common_utils import get_lightgbm


def train_amino_acid_count_model(
    seqs_train: list[str],
    y_train: np.ndarray,
    task: str = "classification",
    random_state: int = 0,
) -> Pipeline:
    # turn off unnecessary scikit-learn and LightGBM warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    amino_acid_counter = CountVectorizer(
        analyzer="char", ngram_range=(1, 2), dtype=np.float32
    )
    clf = get_lightgbm(task, y_train, random_state)
    pipeline = Pipeline([("amino_acid_counts", amino_acid_counter), ("clf", clf)])

    pipeline.fit(seqs_train, y_train)
    return pipeline
