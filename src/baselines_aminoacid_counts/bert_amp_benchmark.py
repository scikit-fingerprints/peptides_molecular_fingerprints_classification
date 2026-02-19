import pandas as pd

from baselines_aminoacid_counts.utils import train_amino_acid_count_model
from common_utils import evaluate, print_df_with_tabs
from data_loading.bert_amp import (
    BERT_AMP_BENCHMARK_DATASET_NAMES,
    load_bert_amp_datasets,
)

if __name__ == "__main__":
    datasets = load_bert_amp_datasets()

    metrics_names = ["recall", "precision", "AUROC", "F1"]
    metrics_names_str = "\t".join(metrics_names)

    results = []
    for current_dataset_name in BERT_AMP_BENCHMARK_DATASET_NAMES:
        print(f"{current_dataset_name}")

        seqs_train, seqs_test, y_train, y_test = datasets[current_dataset_name]

        model = train_amino_acid_count_model(seqs_train, y_train)
        metrics = evaluate(model, seqs_test, y_test)

        result = {name: metrics[name] for name in metrics_names}
        result["dataset_name"] = current_dataset_name
        results.append(result)

    results = pd.DataFrame(results)
    results[metrics_names] = results[metrics_names].round(3)
    results = results[["dataset_name"] + metrics_names]
    print_df_with_tabs(results)
    print("\n")
