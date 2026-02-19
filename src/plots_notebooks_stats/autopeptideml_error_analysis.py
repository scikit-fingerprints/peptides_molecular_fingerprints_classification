import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy.stats import (
    epps_singleton_2samp,
    iqr,
)
from skfp.fingerprints import ECFPFingerprint
from skfp.metrics import extract_pos_proba
from skfp.preprocessing import MolFromAminoseqTransformer

from main_classification_fingerprints.autopeptideml import load_autopeptideml_datasets

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


HYDROPHOBIC_AA = set("AILMFWVY")
CHARGED_AA = set("KRHDE")
POSITIVE_AA = set("KRH")
NEGATIVE_AA = set("DE")
POLAR_AA = set("STNQ")
SPECIAL_AA = set("CGP")

feature_columns = [
    "seq_length",
    "num_hydrophobic",
    "num_charged",
    "num_positive",
    "num_negative",
    "num_polar",
    "num_cysteine",
    "num_glycine",
    "num_proline",
    "frac_hydrophobic",
    "frac_charged",
    "frac_positive",
    "frac_negative",
    "mol_weight",
    "num_heavy_atoms",
    "num_bonds",
    "logP",
    "tpsa",
    "hbd",
    "hba",
    "num_rings",
    "num_rotatable_bonds",
]


def get_predictions(
    seqs_train: np.ndarray,
    seqs_test: np.ndarray,
    y_train: np.ndarray,
):
    """

    :param seqs_train: train sequences
    :param seqs_test: test sequences
    :param y_train: train labels
    :return: test predictions, train molecules, test molecules, train fingerprints, test fingerprints
    """

    # Transform sequences to molecules
    mol_from_aminoseq = MolFromAminoseqTransformer(n_jobs=-1)
    mols_train = mol_from_aminoseq.transform(seqs_train)
    mols_test = mol_from_aminoseq.transform(seqs_test)

    # Transform molecules to fingerprint encodings
    ecfp_fp = ECFPFingerprint(count=True, n_jobs=-1)
    X_train = ecfp_fp.transform(mols_train)
    X_test = ecfp_fp.transform(mols_test)

    # Fit LightGBM and make a prediction
    est = LGBMClassifier(
        n_estimators=500,
        is_unbalance=True,
        importance_type="gain",
        n_jobs=-1,
        random_state=1,
        verbose=-1,
    )

    est.fit(X_train, y_train)
    y_pred = extract_pos_proba(est.predict_proba(X_test))

    return y_pred, mols_train, np.array(mols_test), X_train, X_test


def compute_sequence_features(seq: str):
    """
    :param seq: amino acid sequence
    :return: dictionary with computed features
    """
    seq = seq.upper()
    length = len(seq)

    counts = {
        "seq_length": length,
        "num_hydrophobic": sum(aa in HYDROPHOBIC_AA for aa in seq),
        "num_charged": sum(aa in CHARGED_AA for aa in seq),
        "num_positive": sum(aa in POSITIVE_AA for aa in seq),
        "num_negative": sum(aa in NEGATIVE_AA for aa in seq),
        "num_polar": sum(aa in POLAR_AA for aa in seq),
        "num_cysteine": seq.count("C"),
        "num_glycine": seq.count("G"),
        "num_proline": seq.count("P"),
    }

    counts.update(
        {
            "frac_hydrophobic": counts["num_hydrophobic"] / length,
            "frac_charged": counts["num_charged"] / length,
            "frac_positive": counts["num_positive"] / length,
            "frac_negative": counts["num_negative"] / length,
        }
    )

    return counts


def compute_molecule_features(mol: Chem.Mol):
    """
    :param mol: RDKit Mol object
    :return: dictionary with computed features
    """

    return {
        # Basic size
        "mol_weight": Descriptors.MolWt(mol),
        "num_heavy_atoms": mol.GetNumHeavyAtoms(),
        "num_bonds": mol.GetNumBonds(),
        # Physchem
        "logP": Descriptors.MolLogP(mol),
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        # Topology
        "num_rings": rdMolDescriptors.CalcNumRings(mol),
        "num_rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
    }


def build_feature_dataframe(
    sequences: np.ndarray,
    molecules: np.ndarray,
    errors: np.ndarray,
    labels: np.ndarray,
) -> pd.DataFrame:
    """
    Feature descriptions:

    Sequence-based features:
    - seq_length: Number of amino acids in the peptide.
    - num_hydrophobic: Count of hydrophobic residues (A, I, L, M, F, W, V, Y).
    - num_charged: Count of charged residues (K, R, H, D, E).
    - num_positive: Count of positively charged residues (K, R, H).
    - num_negative: Count of negatively charged residues (D, E).
    - num_polar: Count of polar uncharged residues (S, T, N, Q).
    - num_cysteine: Number of cysteine residues (C).
    - num_glycine: Number of glycine residues (G).
    - num_proline: Number of proline residues (P).
    - frac_hydrophobic: Fraction of hydrophobic residues in the sequence.
    - frac_charged: Fraction of charged residues in the sequence.
    - frac_positive: Fraction of positively charged residues in the sequence.
    - frac_negative: Fraction of negatively charged residues in the sequence.

    Molecule-based (RDKit) features:
    - mol_weight: Molecular weight (Da).
    - num_atoms: Total number of atoms.
    - num_heavy_atoms: Number of non-hydrogen atoms.
    - num_bonds: Total number of bonds.
    - logP: Lipophilicity (octanol/water partition coefficient).
    - tpsa: Topological polar surface area.
    - hbd: Number of hydrogen bond donors.
    - hba: Number of hydrogen bond acceptors.
    - num_rings: Number of rings.
    - num_rotatable_bonds: Number of rotatable bonds.
    """
    rows = []

    for seq, mol in zip(sequences, molecules, strict=False):
        seq_features = compute_sequence_features(seq)
        mol_features = compute_molecule_features(mol)

        row = {
            "sequence": seq,
            **seq_features,
            **mol_features,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df["error"] = errors
    df["label"] = labels

    df = df.sort_values(by="error", ascending=False).reset_index(drop=True)

    return df


def get_feature_dataframe(
    seqs_test: np.ndarray,
    mols_test: np.ndarray,
    prediction_errors: np.ndarray,
    y_test: np.ndarray,
):
    """

    :param seqs_test: test aminoacid sequences
    :param mols_test: test molecules
    :param prediction_errors: prediction error for each sequence
    :param y_test: actual label
    :return: dataframe of features, dataframe of highest error sequences and remaining sequences
    """
    feature_df = build_feature_dataframe(
        seqs_test, mols_test, prediction_errors, y_test
    )

    worst_samples = feature_df[feature_df["error"] >= 0.9]
    best_samples = feature_df[feature_df["error"] < 0.9]

    return feature_df, worst_samples, best_samples


def plot_distributions(
    df: pd.DataFrame,
    worst_samples: pd.DataFrame,
    best_samples: pd.DataFrame,
    save_path: Path,
):
    """

    :param df: dataframe of features
    :param worst_samples: dataframe of highest error samples
    :param best_samples: dataframe of remaining samples
    :param save_path: save path
    :return:
    """

    n_rows = 5
    n_cols = 5
    n_plots = n_rows * n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 18))
    axes = axes.flatten()  # make indexing easy

    for i, col in enumerate(feature_columns):
        ax = axes[i]

        data = df[col].dropna()
        bins = np.histogram_bin_edges(data, bins=30)

        ax.hist(
            worst_samples[col].dropna(),
            bins=bins,
            alpha=0.5,
            density=True,
            label="Worst prediction samples",
        )

        ax.hist(
            best_samples[col].dropna(),
            bins=bins,
            alpha=0.5,
            density=True,
            label="Remaining samples",
        )

        ax.set_title(f"Distribution of {col}", fontsize=10)
        ax.set_xlabel(col, fontsize=9)
        ax.set_ylabel("Density", fontsize=9)

    for j in range(len(feature_columns), n_plots):
        axes[j].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def run_epps_singleton_test(
    worst_samples: pd.DataFrame,
    best_samples: pd.DataFrame,
    save_path: Path = None,
):
    num_samples = len(worst_samples)

    results = []

    for i in range(100):
        np.random.seed(i)
        new_worst = worst_samples.iloc[
            np.random.choice(
                np.arange(worst_samples.shape[0]), num_samples, replace=False
            )
        ]
        new_best = best_samples.iloc[
            np.random.choice(
                np.arange(best_samples.shape[0]), num_samples, replace=False
            )
        ]

        for col in feature_columns:
            x1 = new_worst[col].dropna()
            x2 = new_best[col].dropna()
            # Ignore columns for which we get an error...
            if iqr(np.hstack([x1, x2])) == 0:
                continue

            stat, p_value = epps_singleton_2samp(x1, x2)

            results.append(
                {
                    "fold": i,
                    "feature": col,
                    "es_stat": stat,
                    "p_value": p_value,
                    "n_worst": len(x1),
                    "n_rest": len(x2),
                }
            )

    es_df = pd.DataFrame(results)
    es_df = es_df.groupby(["feature"]).mean().sort_values("p_value")

    es_df = es_df.drop("fold", axis=1)

    if save_path is not None:
        es_df.to_csv(save_path)

    es_df = es_df[es_df["p_value"] <= 0.01].reset_index()
    for row in es_df.to_dict(orient="records"):
        feature, es_stat, p_value = row["feature"], row["es_stat"], row["p_value"]
        print(f"    found {feature} with p-value {p_value} and es_stat {es_stat}")


def run_analysis(seqs_train, seqs_test, y_train, y_test, target_name):
    seqs_train = np.array(seqs_train)
    seqs_test = np.array(seqs_test)
    print(f"Number of samples: {seqs_train.shape[0]}")

    print("Model training and prediction...")
    y_pred, mols_train, mols_test, X_train, X_test = get_predictions(
        seqs_train, seqs_test, y_train
    )

    # Compute and sort total prediction error
    prediction_errors = np.abs(y_test - y_pred)

    print("Building molecular feature dataframe...")
    feature_df, worst_samples, best_samples = get_feature_dataframe(
        seqs_test,
        mols_test,
        prediction_errors,
        y_test,
    )

    print("Running epps singleton test...")
    run_epps_singleton_test(worst_samples, best_samples)

    return seqs_test, mols_test, prediction_errors, y_test


if __name__ == "__main__":
    Path("..", "..", "results", "error_analysis").mkdir(parents=True, exist_ok=True)
    autopeptideml = load_autopeptideml_datasets()

    all_test_set_predictions = []
    for target_name, data in autopeptideml.items():
        print("====================================================")
        print(f"Processing {target_name}...")
        test_set_predictions = run_analysis(*data, target_name=target_name)
        all_test_set_predictions.append(test_set_predictions)

    seqs_test, mols_test, prediction_errors, y_test = zip(
        *all_test_set_predictions, strict=False
    )
    seqs_test = np.concatenate(seqs_test)
    mols_test = np.concatenate(mols_test)
    prediction_errors = np.concatenate(prediction_errors)
    y_test = np.concatenate(y_test)

    print("Processing combined statistic for the benchmark")

    print("Building molecular feature dataframe...")
    feature_df, worst_samples, best_samples = get_feature_dataframe(
        seqs_test, mols_test, prediction_errors, y_test
    )
    save_path = Path(
        "..",
        "..",
        "results",
        "error_analysis",
        "Autopeptideml_all_targets_molecular_feature_distribution.pdf",
    )
    plot_distributions(feature_df, worst_samples, best_samples, save_path)

    print("====================================================")
    print("Running epps singleton test...")
    save_path = Path(
        "..",
        "..",
        "results",
        "error_analysis",
        "Autopeptideml_distribution_change_for_all_targets.csv",
    )
    run_epps_singleton_test(worst_samples, best_samples, save_path)
