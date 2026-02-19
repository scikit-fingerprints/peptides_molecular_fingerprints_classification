from pathlib import Path
from typing import Literal

import pandas as pd

from analyses_sequence_shuffling.utils import (
    does_experiment_exist,
    evaluate_shuffled_seqs_experiment,
    get_avg_per_swap_ratio,
)
from data_loading.bert_amp import (
    BERT_AMP_BENCHMARK_DATASET_NAMES,
    load_bert_amp_datasets,
)


def run_bert_amp_shuffling_experiment(
    output_file: Path,
    shuffle_test: bool = False,
    model_type: Literal["ECFP", "aminoacid_counts", "ESM"] = "ECFP",
) -> None:
    # use existing results to avoid recomputing experiments
    try:
        df = pd.read_csv(output_file)
    except FileNotFoundError:
        df = pd.DataFrame(columns=["dataset_name", "shuffle_test", "swap_ratio", "F1"])

    datasets = load_bert_amp_datasets()

    for swap_ratio in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        print(f"Experiment swap ratio {swap_ratio}")

        for dataset_name in BERT_AMP_BENCHMARK_DATASET_NAMES:
            print(f"\tDataset {dataset_name}")

            if does_experiment_exist(df, shuffle_test, swap_ratio, dataset_name):
                print("\tResult found, skipping")
                continue

            seqs_train, seqs_test, y_train, y_test = datasets[dataset_name]

            result = evaluate_shuffled_seqs_experiment(
                seqs_train,
                seqs_test,
                y_train,
                y_test,
                swap_ratio,
                shuffle_test,
                dataset_name,
                model_type,
                metric="F1",
            )
            df = pd.concat([df, result], ignore_index=True)
            df.to_csv(output_file, index=False)


if __name__ == "__main__":
    for model_type in ["ECFP", "aminoacid_counts", "ESM"]:
        results_dir = Path("..", "..", "results", "shuffling")
        results_dir.mkdir(exist_ok=True)
        output_file = results_dir / f"bert_amp_{model_type}.csv"

        print(model_type)
        print("Experiment without test set shuffling")
        run_bert_amp_shuffling_experiment(
            output_file=output_file,
            shuffle_test=False,
            model_type=model_type,
        )
        print()
        print("Experiment with test set shuffling")
        run_bert_amp_shuffling_experiment(
            output_file=output_file, shuffle_test=True, model_type=model_type
        )
        print()

        df = pd.read_csv(output_file)
        df = get_avg_per_swap_ratio(df, model_type, metric="F1")
        df.to_csv(output_file, index=False)
