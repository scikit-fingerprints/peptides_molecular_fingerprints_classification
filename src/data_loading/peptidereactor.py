import os
from pathlib import Path

import numpy as np
import pandas as pd

from data_loading.utils import load_aminoseqs_from_file


def load_peptidereactor_datasets() -> dict[str, tuple[list[str], np.ndarray]]:
    datasets_dir = Path("..", "..", "data", "PeptideReactor")
    dataset_names = sorted(os.listdir(datasets_dir))

    datasets = {}
    for name in dataset_names:
        seqs_filepath = datasets_dir / name / "seqs.fasta"
        seqs = load_aminoseqs_from_file(seqs_filepath)

        labels_filepath = datasets_dir / name / "classes.txt"
        labels = pd.read_csv(labels_filepath, index_col=False, header=None)
        labels = labels.values.ravel()

        datasets[name] = (seqs, labels)

    return datasets
