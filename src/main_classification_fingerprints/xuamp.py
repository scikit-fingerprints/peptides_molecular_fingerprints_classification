import pandas as pd
from skfp.preprocessing import MolFromAminoseqTransformer

from common_utils import (
    evaluate,
    print_df_with_tabs,
)
from data_loading.xuamp import load_xuamp_dataset
from main_classification_fingerprints.utils import train_fp_model

if __name__ == "__main__":
    seqs_train, seqs_test, y_train, y_test = load_xuamp_dataset()

    mol_from_seq = MolFromAminoseqTransformer(n_jobs=-1)
    mols_train = mol_from_seq.transform(seqs_train)
    mols_test = mol_from_seq.transform(seqs_test)

    metrics_names = ["accuracy", "AUROC", "F1", "MCC", "recall", "specificity"]
    metrics_names_str = "\t".join(metrics_names)

    for fp_name in ["ECFP", "TopologicalTorsion", "RDKit"]:
        print(fp_name)

        model = train_fp_model(fp_name, mols_train, y_train)
        metrics = evaluate(model, mols_test, y_test)

        results = {name: metrics[name] for name in metrics_names}
        results = pd.DataFrame([results])
        results[metrics_names] = results[metrics_names].round(3)
        print_df_with_tabs(results)
        print("\n")
