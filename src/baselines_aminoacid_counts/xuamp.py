import pandas as pd

from baselines_aminoacid_counts.utils import train_amino_acid_count_model
from common_utils import evaluate, print_df_with_tabs
from data_loading.xuamp import load_xuamp_dataset

if __name__ == "__main__":
    seqs_train, seqs_test, y_train, y_test = load_xuamp_dataset()

    metrics_names = ["accuracy", "AUROC", "F1", "MCC", "recall", "specificity"]
    metrics_names_str = "\t".join(metrics_names)

    model = train_amino_acid_count_model(seqs_train, y_train)
    metrics = evaluate(model, seqs_test, y_test)

    results = {name: metrics[name] for name in metrics_names}
    results = pd.DataFrame([results])
    results[metrics_names] = results[metrics_names].round(3)
    print_df_with_tabs(results)
    print("\n")
