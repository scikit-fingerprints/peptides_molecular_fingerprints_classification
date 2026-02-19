from pathlib import Path

import numpy as np

from data_loading.utils import load_aminoseqs_from_file


def load_xuamp_dataset() -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    datasets_dir = Path("..", "..", "data", "Xu_AMP")

    seqs_train_neg = load_aminoseqs_from_file(datasets_dir / "train_negative.fasta")
    seqs_train_pos = load_aminoseqs_from_file(datasets_dir / "train_positive.fasta")
    seqs_train = seqs_train_neg + seqs_train_pos

    seqs_test_neg = load_aminoseqs_from_file(datasets_dir / "test_negative.fasta")
    seqs_test_pos = load_aminoseqs_from_file(datasets_dir / "test_positive.fasta")
    seqs_test = seqs_test_neg + seqs_test_pos

    y_train = np.array([0] * len(seqs_train_neg) + [1] * len(seqs_train_pos))
    y_test = np.array([0] * len(seqs_test_neg) + [1] * len(seqs_test_pos))

    return seqs_train, seqs_test, y_train, y_test
