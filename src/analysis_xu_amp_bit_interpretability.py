import os
import shutil
import warnings
from collections import Counter

import numpy as np
from rdkit.Chem import Draw, Mol, MolFromSmiles, MolToSmiles
from rdkit.Chem.rdFingerprintGenerator import (AdditionalOutput,
                                               GetMorganGenerator)
from rdkit.Chem.rdmolops import FindAtomEnvironmentOfRadiusN, PathToSubmol
from tqdm import tqdm

from common import train_fp_model
from src.appendix_xu_amp import load_dataset as load_xu_amp_dataset

IMAGES_DIR = "images"


def get_mol_patterns(mol: Mol, top_idxs: np.ndarray) -> Counter:
    fpgen = GetMorganGenerator(radius=2)
    ao = AdditionalOutput()
    ao.CollectBitInfoMap()
    fpgen.GetCountFingerprint(mol, additionalOutput=ao)

    # mapping: bit idx -> tuple of tuples (atom idx, radius)
    bit_info = ao.GetBitInfoMap()

    patterns = Counter()
    for idx in top_idxs:
        # particular bit may not be set in a few molecules
        try:
            bit_features = bit_info[idx]
        except:
            continue
        for atom_idx, radius in bit_features:
            if radius == 0:
                atom = mol.GetAtomWithIdx(atom_idx).GetSymbol()
                patterns[atom] += 1
            else:
                env = FindAtomEnvironmentOfRadiusN(mol, radius, atom_idx)
                amap = {}
                submol = PathToSubmol(mol, env, atomMap=amap)
                smiles = MolToSmiles(submol)
                patterns[smiles] += 1

    return patterns


def save_pattern_images(patterns: list[tuple[str, int]]) -> None:
    shutil.rmtree(IMAGES_DIR, ignore_errors=True)
    os.mkdir(IMAGES_DIR)

    for idx, (smiles, _) in enumerate(patterns):
        mol = MolFromSmiles(smiles, sanitize=False)
        img = Draw.MolsToGridImage([mol], molsPerRow=1, legends=[smiles])
        img.save(f"{IMAGES_DIR}/{idx}.png")


if __name__ == "__main__":
    # turn off unnecessary scikit-learn warnings
    warnings.filterwarnings("ignore", category=FutureWarning)

    mols_train, mols_test, y_train, y_test = load_xu_amp_dataset()
    mols = mols_train + mols_test
    y = np.concatenate([y_train, y_test])

    pipeline = train_fp_model(
        fp_name="ECFP",
        mols_train=mols,
        y_train=y,
        task="classification",
        random_state=0,
    )
    clf = pipeline[-1]

    # top 5 features
    top_idxs = np.argpartition(clf.feature_importances_, -50)[-50:]

    all_patterns_counts = Counter()
    for mol in tqdm(mols):
        mol_patterns = get_mol_patterns(mol, top_idxs)
        all_patterns_counts += mol_patterns

    all_patterns_counts = sorted(
        all_patterns_counts.items(), key=lambda x: x[1], reverse=True
    )
    save_pattern_images(all_patterns_counts)
