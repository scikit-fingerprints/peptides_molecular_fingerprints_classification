import numpy as np
import pandas as pd
from skfp.metrics import extract_pos_proba, multioutput_auprc_score
from skfp.preprocessing import MolFromAminoseqTransformer
from sklearn.metrics import f1_score, roc_auc_score

from baselines_aminoacid_counts.utils import train_amino_acid_count_model
from baselines_esm.utils import train_esm_model
from main_classification_fingerprints.utils import train_fp_model


def evaluate_shuffled_seqs_experiment(
    seqs_train: np.ndarray | list[str],
    seqs_test: np.ndarray | list[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
    swap_ratio: float,
    shuffle_test: bool,
    dataset_name: str,
    model_type: str,
    metric: str = "AUROC",
) -> pd.DataFrame:
    mol_from_seq = MolFromAminoseqTransformer(valid_only=True, n_jobs=-1)

    seqs_train = shuffle_aminoseqs(seqs_train, swap_ratio)
    if shuffle_test:
        seqs_test = shuffle_aminoseqs(seqs_test, swap_ratio)

    if model_type == "ECFP":
        mols_train, y_train = mol_from_seq.transform_x_y(seqs_train, y_train)
        mols_test, y_test = mol_from_seq.transform_x_y(seqs_test, y_test)
        model = train_fp_model("ECFP", mols_train, y_train)
        y_pred_proba = model.predict_proba(mols_test)
        y_pred_proba = extract_pos_proba(y_pred_proba)
    else:
        if model_type == "aminoacid_counts":
            model = train_amino_acid_count_model(seqs_train, y_train)
        else:
            model = train_esm_model(seqs_train, y_train)

        y_pred_proba = model.predict_proba(seqs_test)
        y_pred_proba = extract_pos_proba(y_pred_proba)

    result = {
        "dataset_name": dataset_name,
        "shuffle_test": shuffle_test,
        "swap_ratio": swap_ratio,
        "model_type": model_type,
    }

    if metric == "AUROC":
        result["AUROC"] = roc_auc_score(y_test, y_pred_proba)
    elif metric == "AUPRC":
        # LRGB with multiple targets
        result["AUPRC"] = multioutput_auprc_score(y_test, y_pred_proba)
    elif metric == "F1":
        y_pred = y_pred_proba >= 0.5
        result["F1"] = f1_score(y_test, y_pred)
    else:
        raise ValueError(f"Metric {metric} not supported.")

    result = pd.DataFrame([result])
    return result


def shuffle_aminoseqs(seqs: np.ndarray | list[str], swap_ratio: float) -> list[str]:
    # shuffle amino acids in sequences; `swap_proba` is the ratio of pairs that get swapped
    return [proba_swap(aminoseq, swap_ratio) for aminoseq in seqs]


def proba_swap(aminoseq: str, swap_proba: float) -> str:
    aminoseq = np.array(list(aminoseq))

    seq_len = len(aminoseq)

    # determine the number of elements to shuffle
    n_to_shuffle = int(np.floor(swap_proba * len(aminoseq)))

    # create index for shuffling
    rng_gen = np.random.default_rng(seed=0)
    idx = rng_gen.choice(seq_len, n_to_shuffle, replace=False)
    subsequence = aminoseq[idx]

    rng_gen.shuffle(subsequence)

    aminoseq[idx] = subsequence

    return "".join(aminoseq)


def does_experiment_exist(
    df: pd.DataFrame,
    shuffle_test: bool,
    swap_ratio: float,
    dataset_name: str | None = None,
) -> bool:
    if dataset_name is not None:
        subset = (
            (df["dataset_name"] == dataset_name)
            & (df["shuffle_test"] == shuffle_test)
            & (df["swap_ratio"] == swap_ratio)
        )
    else:
        subset = (df["shuffle_test"] == shuffle_test) & (df["swap_ratio"] == swap_ratio)

    return subset.any()


def get_avg_per_swap_ratio(
    df: pd.DataFrame, model_type: str, metric: str = "AUROC"
) -> pd.DataFrame:
    df = df[df["dataset_name"] != "overall_average"]

    df_avg = (
        df[["shuffle_test", "swap_ratio", metric]]
        .groupby(["shuffle_test", "swap_ratio"])
        .mean()
    )
    df_avg["dataset_name"] = "overall_average"
    df_avg["model_type"] = model_type
    df_avg = df_avg.reset_index()
    df = pd.concat([df, df_avg], ignore_index=True)
    df = df.drop_duplicates()
    return df
