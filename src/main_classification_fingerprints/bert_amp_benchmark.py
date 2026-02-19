import pandas as pd
from skfp.preprocessing import MolFromAminoseqTransformer

from common_utils import evaluate, print_df_with_tabs
from data_loading.bert_amp import (
    BERT_AMP_BENCHMARK_DATASET_NAMES,
    load_bert_amp_datasets,
)
from main_classification_fingerprints.utils import train_fp_model

if __name__ == "__main__":
    datasets = load_bert_amp_datasets()

    mol_from_seq = MolFromAminoseqTransformer(n_jobs=-1)

    metrics_names = ["recall", "precision", "AUROC", "F1"]
    metrics_names_str = "\t".join(metrics_names)

    for fp_name in ["ECFP", "TopologicalTorsion", "RDKit"]:
        print(f"Processing {fp_name} fingerprint")
        results = []

        for current_dataset_name in BERT_AMP_BENCHMARK_DATASET_NAMES:
            print(f"{current_dataset_name}")

            seqs_train, seqs_test, y_train, y_test = datasets[current_dataset_name]

            mols_train = mol_from_seq.transform(seqs_train)
            mols_test = mol_from_seq.transform(seqs_test)

            model = train_fp_model(fp_name, mols_train, y_train)
            metrics = evaluate(model, mols_test, y_test)

            result = {name: metrics[name] for name in metrics_names}
            result["dataset_name"] = current_dataset_name
            results.append(result)

        results = pd.DataFrame(results)
        results[metrics_names] = results[metrics_names].round(3)
        results = results[["dataset_name"] + metrics_names]
        print_df_with_tabs(results)
        print("\n")
