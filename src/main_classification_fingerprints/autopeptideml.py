import pandas as pd
from skfp.preprocessing import MolFromAminoseqTransformer

from common_utils import evaluate
from data_loading.autopeptideml import load_autopeptideml_datasets
from main_classification_fingerprints.utils import train_fp_model

if __name__ == "__main__":
    datasets = load_autopeptideml_datasets()

    mol_from_seq = MolFromAminoseqTransformer(n_jobs=-1)

    for fp_name in ["ECFP", "TopologicalTorsion", "RDKit"]:
        all_metrics = []
        for dataset_name, (seqs_train, seqs_test, y_train, y_test) in datasets.items():
            print(dataset_name)

            mols_train = mol_from_seq.transform(seqs_train)
            mols_test = mol_from_seq.transform(seqs_test)

            model = train_fp_model(fp_name, mols_train, y_train)
            metrics = evaluate(model, mols_test, y_test)

            for name, value in metrics.items():
                print(f"\t{name}: {value:.3f}")
            print()

            all_metrics.append(metrics)

        print("Overall metrics:")
        all_metrics = pd.DataFrame(all_metrics)
        for name in all_metrics:
            mean = all_metrics[name].mean()
            std = all_metrics[name].std()
            print(f"{name}: {mean:.3f} +- {std:.3f}")
