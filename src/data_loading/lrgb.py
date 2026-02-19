from typing import Literal

import numpy as np
from rdkit.Chem import Mol, MolFromSequence
from skfp.datasets.lrgb import (
    load_lrgb_mol_splits,
    load_peptides_func,
    load_peptides_struct,
)
from skfp.preprocessing import MolFromSmilesTransformer


def load_lrgb_dataset(
    dataset_name: str,
    return_type: Literal["mol", "SMILES", "aminoseq"] = "mol",
) -> (
    tuple[list[Mol], list[Mol], np.ndarray, np.ndarray]
    | tuple[list[str], list[str], np.ndarray, np.ndarray]
):
    mol_type = "aminoseq" if return_type == "aminoseq" else "SMILES"
    if dataset_name == "Peptides-func":
        seqs, y = load_peptides_func(mol_type=mol_type)
    else:
        seqs, y = load_peptides_struct(mol_type=mol_type)

    train_idx, valid_idx, test_idx = load_lrgb_mol_splits(dataset_name)
    train_idxs = train_idx + valid_idx

    seqs_train = np.array(seqs)[train_idxs]
    seqs_test = np.array(seqs)[test_idx]

    y_train = y[train_idxs]
    y_test = y[test_idx]

    if return_type == "SMILES":
        seqs_train = seqs_train.tolist()
        seqs_test = seqs_test.tolist()
        return seqs_train, seqs_test, y_train, y_test
    elif return_type == "aminoseq":
        # some aminoacid sequences have modified amino acids with nonstandard notation
        # we simply filter them out
        valid_seqs_train = _get_valid_seqs_idxs(seqs_train)
        valid_seqs_test = _get_valid_seqs_idxs(seqs_test)

        seqs_train = seqs_train[valid_seqs_train].tolist()
        seqs_test = seqs_test[valid_seqs_test].tolist()

        y_train = y_train[valid_seqs_train]
        y_test = y_test[valid_seqs_test]

        return seqs_train, seqs_test, y_train, y_test
    else:
        # return_type "mol"
        mol_transformer = MolFromSmilesTransformer(n_jobs=-1)
        mols_train = mol_transformer.transform(seqs_train)
        mols_test = mol_transformer.transform(seqs_test)
        return mols_train, mols_test, y_train, y_test


def _get_valid_seqs_idxs(seqs: list[str]) -> list[bool]:
    valid = []
    for seq in seqs:
        if not all(s.isalpha() for s in seq):
            valid.append(False)
            continue

        try:
            mol = MolFromSequence(seq)
            valid.append(bool(mol))
        except:
            valid.append(False)

    return valid
