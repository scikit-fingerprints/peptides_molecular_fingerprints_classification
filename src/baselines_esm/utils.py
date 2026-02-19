import warnings
from functools import lru_cache

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from common_utils import get_lightgbm


class ESMEmbedder(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(
            "facebook/esm2_t12_35M_UR50D",
            trust_remote_code=True,
            device=self.device,
        )
        self.model = self.model.half()

    def fit(self, *args, **kwargs):  # noqa: ARG002
        return self

    def transform(self, X: list[str]) -> np.ndarray:
        with torch.autocast(device_type=self.device, dtype=torch.float16):
            return self.model.encode(X, batch_size=64, convert_to_numpy=True)


@lru_cache
def get_esm_embedder() -> ESMEmbedder:
    return ESMEmbedder()  # avoid reloading the model


def train_esm_model(
    seqs_train: list[str],
    y_train: np.ndarray,
    task: str = "classification",
) -> Pipeline:
    # turn off unnecessary scikit-learn and LightGBM warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    esm_embedder = get_esm_embedder()
    clf = get_lightgbm(task, y_train, random_state=0)
    pipeline = Pipeline([("esm_embedder", esm_embedder), ("clf", clf)])

    pipeline.fit(seqs_train, y_train)
    return pipeline
