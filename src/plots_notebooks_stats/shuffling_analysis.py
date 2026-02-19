from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analyses_sequence_shuffling.utils import get_avg_per_swap_ratio

DATASET_NAMES = [
    "autopeptideml",
    "bert_amp",
    "lrgb",
    "peptidereactor",
    "xuamp",
]
DATASET_NICE_NAMES_MAPPING = {
    "autopeptideml": "AutoPeptideML",
    "bert_amp": "BERT benchmark",
    "lrgb": "Peptides-func (LRGB)",
    "peptidereactor": "PeptideReactor",
    "xuamp": "XUAMP",
}

MODEL_NAMES = {"ECFP", "aminoacid_counts", "ESM"}
MODEL_NICE_NAMES_MAPPING = {
    "ECFP": "ECFP",
    "aminoacid_counts": "amino acid counts",
    "ESM": "ESM2",
}

COLORS = [
    "#97DFFC",
    "#2C0735",
    "#4dd384",
    "#5758fe",
    "#ff7f66",
]

RESULTS_DIR = Path("..", "..", "results", "shuffling")
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(dataset_name: str, model_name: str) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(RESULTS_DIR / f"{dataset_name}_{model_name}.csv")

    # metric differs between datasets, but other columns are the same
    names = set(df.columns) - {
        "dataset_name",
        "shuffle_test",
        "swap_ratio",
        "model_type",
    }
    metric = next(iter(names))

    df = get_avg_per_swap_ratio(df, model_name, metric)
    df = (
        df[df["dataset_name"] == "overall_average"]
        .reset_index(drop=True)
        .drop(["model_type", "dataset_name"], axis=1)
    )

    return {
        "train_only": df[~df["shuffle_test"]].drop("shuffle_test", axis=1),
        "train_and_test": df[df["shuffle_test"]].drop("shuffle_test", axis=1),
    }


def build_dataset_dict(dataset_name: str) -> dict[str, dict[str, pd.DataFrame]]:
    return {
        model_name: load_dataset(dataset_name, model_name) for model_name in MODEL_NAMES
    }


def make_summary_tables(
    datasets_dict: dict[str, dict[str, dict[str, pd.DataFrame]]],
) -> None:
    swap_ratios = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    save_path = RESULTS_DIR / "tables_for_display"
    save_path.mkdir(parents=True, exist_ok=True)

    for dataset, models_dict in datasets_dict.items():
        df = pd.DataFrame()
        df["swap_ratio"] = swap_ratios
        for model, data in models_dict.items():
            metric = data["train_only"].columns[1]

            df[f"{model}_train_only"] = np.round(
                data["train_only"][metric].values * 100, 2
            )
            df[f"{model}_train_and_test"] = np.round(
                data["train_and_test"][metric].values * 100, 2
            )

        delta_dict = (df.iloc[-1] - df.iloc[0]).to_dict()
        delta_dict = {k: np.round(delta, 2) for k, delta in delta_dict.items()}

        df = pd.concat([df, pd.DataFrame([delta_dict])], ignore_index=True)

        df["swap_ratio"] = [
            "0.0",
            "0.1",
            "0.2",
            "0.3",
            "0.4",
            "0.5",
            "0.6",
            "0.7",
            "0.8",
            "0.9",
            "1.0",
            "delta",
        ]

        df.to_csv(save_path / f"{dataset}.csv", index=False)


def make_model_shuffling_plots(
    datasets_dict: dict[str, dict[str, dict[str, pd.DataFrame]]],
) -> None:
    for model_name in MODEL_NAMES:
        model_data = {k: v[model_name] for k, v in datasets_dict.items()}

        f = plt.figure(figsize=(14 * 0.9, 10 * 0.9))

        shuffling_ratios = [0.0, 1.0]
        for (dataset_name, shuffling_dict), color in zip(
            model_data.items(), COLORS, strict=False
        ):
            train_only = shuffling_dict["train_only"]
            train_and_test = shuffling_dict["train_and_test"]

            nice_dataset_name = DATASET_NICE_NAMES_MAPPING[dataset_name]
            metric_name = train_only.columns[1]
            shuffling_ratios = train_only["swap_ratio"].values

            plt.plot(
                shuffling_ratios,
                train_only[metric_name].values,
                "-o",
                label=f"{nice_dataset_name} ({metric_name}) train-only",
                markersize=3,
                color=color,
            )

            plt.plot(
                shuffling_ratios,
                train_and_test[metric_name].values,
                "--o",
                label=f"{nice_dataset_name} ({metric_name}) train-and-test",
                markersize=3,
                color=color,
            )

        plt.legend()
        plt.xlabel("Shuffling ratio")
        plt.xticks(shuffling_ratios)
        plt.ylabel("Metric value")
        plt.ylim(0.5, 1.0)

        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"{model_name}.pdf")


def make_ecfp_train_only_shuffling_plot(
    datasets_dict: dict[str, dict[str, dict[str, pd.DataFrame]]],
) -> None:
    model_data = {k: v["ECFP"] for k, v in datasets_dict.items()}

    f = plt.figure(figsize=(14 * 0.9, 10 * 0.9))

    shuffling_ratios = [0.0, 1.0]
    for (dataset_name, shuffling_dict), color in zip(
        model_data.items(), COLORS, strict=False
    ):
        train_only = shuffling_dict["train_only"]

        nice_dataset_name = DATASET_NICE_NAMES_MAPPING[dataset_name]
        metric_name = train_only.columns[1]
        shuffling_ratios = train_only["swap_ratio"].values

        plt.plot(
            shuffling_ratios,
            train_only[metric_name].values,
            "-o",
            label=f"{nice_dataset_name} ({metric_name})",
            markersize=3,
            color=color,
        )

    plt.legend(fontsize="x-large", loc="lower left")
    plt.xlabel("Shuffling ratio")
    plt.xticks(shuffling_ratios)
    plt.ylabel("Metric value")
    plt.ylim(0.5, 1.0)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "ECFP_train_only.pdf")


if __name__ == "__main__":
    datasets_dict = {name: build_dataset_dict(name) for name in DATASET_NAMES}

    make_summary_tables(datasets_dict)
    make_model_shuffling_plots(datasets_dict)
    make_ecfp_train_only_shuffling_plot(datasets_dict)
