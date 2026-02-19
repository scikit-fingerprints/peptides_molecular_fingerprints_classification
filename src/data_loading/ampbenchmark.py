from pathlib import Path

import numpy as np
import pandas as pd
from skfp.bases import BaseFingerprintTransformer
from skfp.preprocessing import MolFromAminoseqTransformer
from sklearn.pipeline import make_pipeline
from tqdm import tqdm

AMPBENCHMARK_DATASETS_DIR = Path("..", "..", "data", "AMPBenchmark")


def load_5_reps_ampbenchmark_dataset(
    method: str,
) -> list[tuple[np.ndarray, np.ndarray]]:
    reps = []
    print("    loading training data")
    for i in range(1, 6):
        file_name = f"Training_data_sampling_method={method}_rep{i}.fasta"
        file_path = AMPBENCHMARK_DATASETS_DIR / "train_sequences" / file_name
        _, seqs, labels = load_from_file(file_path)
        reps.append((seqs, labels))

    return reps


def load_from_file(filepath: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = []
    aminoseqs = []
    aminoseq_buffer = []
    labels = []
    with open(filepath) as file:
        for line in file:
            if not line.startswith(">") and line.strip():
                aminoseq_buffer.append(line.strip())
                continue

            if aminoseq_buffer:
                aminoseqs.append("".join(aminoseq_buffer))
                aminoseq_buffer = []

            ids.append(line.strip()[1:])

            if "AMP=1" in line:
                labels.append(1)
            elif "AMP=0" in line:
                labels.append(0)
            else:
                raise ValueError("All id strings have to contain class information")

        if aminoseq_buffer:
            aminoseqs.append("".join(aminoseq_buffer))

    return np.array(ids), np.array(aminoseqs), np.array(labels)


def load_test_data(
    fp_transformer: BaseFingerprintTransformer | None = None,
    batch_size: int = 1024,
    return_sequences: bool = False,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    if fp_transformer is None and not return_sequences:
        raise ValueError("fp_transformer can be None only if return_sequences=True")

    file_path = AMPBENCHMARK_DATASETS_DIR / "AMPBenchmark_public.fasta"
    indices, seqs, labels = load_from_file(file_path)

    if return_sequences:
        test_data = []
        for i in range(1, 6):
            idxs = pd.Series(indices).str.contains(f"rep{i}").values
            test_data.append(seqs[idxs])

        return test_data, labels, indices

    print("Converting test dataset to molecules")
    mol_from_seq = MolFromAminoseqTransformer(n_jobs=-1)
    pipeline = make_pipeline(mol_from_seq, fp_transformer)

    fps = []
    for idx in tqdm(range(0, len(seqs), batch_size), total=len(seqs) // batch_size + 1):
        fps.append(pipeline.transform(seqs[idx : idx + batch_size]))

    fps = np.vstack(fps)

    test_data = []
    for i in range(1, 6):
        idxs = pd.Series(indices).str.contains(f"rep{i}").values
        test_data.append(fps[idxs])

    return test_data, labels, indices
