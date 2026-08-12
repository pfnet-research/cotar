"""
Minimal inference example for COTAR.

Loads the bundled pretrained model and predicts bond orders for one
demonstration molecule from its 3D coordinates. The complete raw data and the
internal data-generation, production-training, and large-scale evaluation
infrastructure are not part of this reduced peer-review release.

    python examples/example_inference.py
"""

import os

import torch
from rdkit import Chem

from cotar import COTAR

DEMO_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "demo")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load the bundled pretrained model.
    model = COTAR.from_pretrained(device=device)

    # Read a demonstration molecule (3D coordinates, explicit hydrogens).
    mol = Chem.MolFromMolFile(os.path.join(DEMO_DIR, "ethanol.sdf"), removeHs=False)
    print("atoms:", mol.GetNumAtoms())

    # Predict bonds from geometry alone.
    result = model.predict(mol)
    for i, j, bond_type in result["bonds"]:
        print(f"atom {i} - atom {j}: {bond_type}")

    # Apply the predicted bonds to obtain a new RDKit molecule.
    new_mol = model.update_bonds(mol)
    print("predicted SMILES:", Chem.MolToSmiles(new_mol))


if __name__ == "__main__":
    main()
