"""Train a small COTAR model on the bundled demonstration structures.

Run from the repository root:

    uv run python examples/example_training.py

This fixed, demonstration-only example is not intended to reproduce the paper
model or benchmarks.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from vesin import NeighborList

from cotar import COTAR
from cotar.models.model import BondPredictionModel
from cotar.utils import constants as const


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "demo"
OUTPUT_DIR = ROOT / "outputs" / "demo_training"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 10
DISTANCE_CUTOFF = 3.0
HIDDEN_NF = 32
N_LAYERS = 4
LEARNING_RATE = 3.0e-3


def load_sample(path: Path, neighbors: NeighborList) -> tuple[dict, torch.Tensor]:
    """Build one model batch and its edge labels from an SDF file."""
    mol = Chem.MolFromMolFile(str(path), removeHs=False)
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    positions = np.asarray(mol.GetConformer().GetPositions())

    src, dst, distances = neighbors.compute(
        points=positions,
        box=np.eye(3) * 1000.0,
        periodic=False,
        quantities="ijd",
    )
    edge_index = np.stack([src, dst], axis=1)

    one_hot = np.zeros((len(symbols), const.N_ATOM_TYPES), dtype=np.float32)
    for atom_index, symbol in enumerate(symbols):
        one_hot[atom_index, const.ATOM2IDX[symbol]] = 1.0

    bonds = {}
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        label = const.BOND_STR2IDX[str(bond.GetBondType())]
        bonds[(i, j)] = bonds[(j, i)] = label
    targets = [bonds.get((int(i), int(j)), const.NOBOND_IDX) for i, j in edge_index]

    n_atoms, n_edges = len(symbols), len(edge_index)
    batch = {
        "one_hot": torch.tensor(one_hot, device=DEVICE).unsqueeze(0),
        "edge_index": torch.tensor(
            edge_index, dtype=const.TORCH_INT, device=DEVICE
        ).unsqueeze(0),
        "edge_attr": torch.tensor(
            distances.reshape(-1, 1), dtype=const.TORCH_FLOAT, device=DEVICE
        ).unsqueeze(0),
        "node_mask": torch.ones(1, n_atoms, 1, device=DEVICE),
        "edge_mask": torch.ones(1, n_edges, 1, device=DEVICE),
    }
    return batch, torch.tensor(targets, dtype=torch.long, device=DEVICE)


def main() -> None:
    torch.manual_seed(42)
    neighbors = NeighborList(cutoff=DISTANCE_CUTOFF, full_list=True)
    samples = [load_sample(path, neighbors) for path in sorted(DATA_DIR.glob("*.sdf"))]

    model = BondPredictionModel(
        in_node_nf=const.N_ATOM_TYPES,
        in_edge_nf=1,
        hidden_nf=HIDDEN_NF,
        out_edge_nf=const.N_RDBOND_TYPES,
        n_layers=N_LAYERS,
        device=DEVICE,
        predict_atom_props=False,
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    print(f"device: {DEVICE}")
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        for batch, target in samples:
            loss = F.cross_entropy(model(batch).squeeze(0), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"epoch {epoch:02d}/{EPOCHS}: loss={total_loss / len(samples):.6f}")

    config = {
        "data": {"distance_cutoff": DISTANCE_CUTOFF},
        "model": {
            "hidden_nf": HIDDEN_NF,
            "n_layers": N_LAYERS,
            "predict_atom_props": False,
        },
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = OUTPUT_DIR / "demo_model.pt"
    state_dict = {
        name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
    }
    torch.save({"config": config, "state_dict": state_dict}, checkpoint_path)

    predictor = COTAR.from_checkpoint(checkpoint_path, device=str(DEVICE))
    ethanol = Chem.MolFromMolFile(str(DATA_DIR / "ethanol.sdf"), removeHs=False)
    result = predictor.predict(ethanol)
    print(f"saved: {checkpoint_path}")
    print(f"reload check: predicted {len(result['bonds'])} bonds for ethanol.sdf")


if __name__ == "__main__":
    main()
