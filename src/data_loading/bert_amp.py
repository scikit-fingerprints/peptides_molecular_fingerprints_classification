from pathlib import Path

import numpy as np

BERT_AMP_BENCHMARK_DATASET_NAMES = [
    "ADAPTABLE",
    "APD",
    "CAMP",
    "dbAMP",
    "DRAMP",
    "YADAMP",
]


def load_bert_amp_datasets() -> dict[
    str, tuple[list[str], list[str], np.ndarray, np.ndarray]
]:
    datasets_dir = Path("..", "..", "data", "BERT_AMP_benchmark")

    datasets = {}
    for name in BERT_AMP_BENCHMARK_DATASET_NAMES:
        train_filepath = datasets_dir / "preprocessed_datasets" / f"{name}_train.fasta"
        test_filepath = datasets_dir / "preprocessed_datasets" / f"{name}_test.fasta"

        seqs_train, y_train = _load_bert_amp_aminoseqs(train_filepath)
        seqs_test, y_test = _load_bert_amp_aminoseqs(test_filepath)

        datasets[name] = (seqs_train, seqs_test, y_train, y_test)

    return datasets


def _load_bert_amp_aminoseqs(filepath: str | Path) -> tuple[list[str], np.ndarray]:
    seqs_pos = []
    seqs_neg = []
    with open(filepath) as file:
        lines = file.readlines()
        i = 0
        while i < len(lines):
            line = lines[i]
            if line.startswith(">") and "for AMP" in line:
                seqs_pos.append(lines[i + 1].strip())
            elif line.startswith(">") and "for NAMP" in line:
                seqs_neg.append(lines[i + 1].strip())
            i += 2

    y_pos = np.ones(len(seqs_pos))
    y_neg = np.zeros(len(seqs_neg))

    seqs = seqs_pos + seqs_neg
    y = np.concatenate((y_pos, y_neg))

    return seqs, y
