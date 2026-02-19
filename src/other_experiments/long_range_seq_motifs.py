import numpy as np
import torch
from datasets import Dataset
from skfp.preprocessing import MolFromAminoseqTransformer
from sklearn.metrics import matthews_corrcoef
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from baselines_aminoacid_counts.utils import train_amino_acid_count_model
from common_utils import evaluate
from data_loading.xuamp import load_xuamp_dataset
from main_classification_fingerprints.utils import train_fp_model


def load_data() -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    seqs_train, seqs_test, _, _ = load_xuamp_dataset()

    # label = is there a charged sequence motif "KKK" or "RRR"
    def seq_to_label(seq: str) -> int:
        return int(any(motif in seq for motif in ["KKK", "RRR"]))

    y_train = np.array([seq_to_label(s) for s in seqs_train])
    y_test = np.array([seq_to_label(s) for s in seqs_test])

    return seqs_train, seqs_test, y_train, y_test


def train_fp_models(
    seqs_train: list[str],
    seqs_test: list[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> None:
    mol_from_aminoseq = MolFromAminoseqTransformer(n_jobs=-1)
    mols_train = mol_from_aminoseq.transform(seqs_train)
    mols_test = mol_from_aminoseq.transform(seqs_test)

    for fp_name in ["ECFP", "TopologicalTorsion", "RDKit"]:
        model = train_fp_model(fp_name, mols_train, y_train)
        metrics = evaluate(model, mols_test, y_test)
        mcc = metrics["MCC"]
        print(f"{fp_name} MCC: {mcc:.3f}")


def train_aminoacid_count_model(
    seqs_train: list[str],
    seqs_test: list[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> None:
    model = train_amino_acid_count_model(seqs_train, y_train)
    metrics = evaluate(model, seqs_test, y_test)
    mcc = metrics["MCC"]
    print(f"Amino acid counts MCC: {mcc:.3f}")


def train_esm2_finetuned_model(
    seqs_train: list[str],
    seqs_test: list[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> None:
    model_name = "facebook/esm2_t12_35M_UR50D"

    data_train = Dataset.from_dict({"seq": seqs_train, "labels": y_train})
    data_test = Dataset.from_dict({"seq": seqs_test, "labels": y_test})

    tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)

    def tokenize(examples):
        # ESM expects space-separated amino acids
        seqs = [" ".join(list(s)) for s in examples["seq"]]
        return tokenizer(
            seqs,
            add_special_tokens=True,
            truncation=True,
            max_length=tokenizer.model_max_length,
        )

    data_train = data_train.map(tokenize, batched=True, remove_columns=["seq"])
    data_test = data_test.map(tokenize, batched=True, remove_columns=["seq"])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, problem_type="single_label_classification"
    )

    args = TrainingArguments(
        output_dir="./hf_esm_files",
        logging_strategy="steps",
        logging_steps=10,
        per_device_train_batch_size=64,
        learning_rate=5e-5,
        weight_decay=0.01,
        num_train_epochs=2,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=0,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"MCC": matthews_corrcoef(labels, preds)}

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=data_train,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    y_pred_logits = trainer.predict(data_test).predictions
    y_pred = np.argmax(y_pred_logits, axis=-1)
    mcc = matthews_corrcoef(y_test, y_pred)
    print(f"ESM2 MCC: {mcc:.3f}")


if __name__ == "__main__":
    seqs_train, seqs_test, y_train, y_test = load_data()

    train_fp_models(seqs_train, seqs_test, y_train, y_test)
    train_aminoacid_count_model(seqs_train, seqs_test, y_train, y_test)
    train_esm2_finetuned_model(seqs_train, seqs_test, y_train, y_test)
