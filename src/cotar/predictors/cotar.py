import torch
import numpy as np
from rdkit import Chem
from vesin import NeighborList

from cotar.models.model import BondPredictionModel
from cotar.utils import constants as const


class COTAR:
    """
    COTAR: bond-order predictor.

    Predicts bond types from molecular geometry using a trained GNN model.

    Example:
        >>> from cotar import COTAR
        >>> model = COTAR.from_checkpoint("checkpoint.pt")
        >>>
        >>> # Predict bonds for an RDKit Mol
        >>> result = model.predict(mol)
        >>> print(result['bonds'])
        >>>
        >>> # Update Mol with predicted bonds
        >>> new_mol = model.update_bonds(mol)
    """

    def __init__(
        self,
        model: BondPredictionModel,
        device: torch.device,
        distance_cutoff: float = 3.0,
        config: dict = None,
        use_pbc: bool = True,
    ):
        """
        Initialize COTAR predictor.

        Args:
            model: Trained BondPredictionModel
            device: torch device
            distance_cutoff: Distance cutoff for neighbor search (Angstrom)
            config: Optional training configuration dictionary
            use_pbc: Whether to use periodic boundary conditions for dict input
                containing ``cell`` and ``pbc`` (default: True)
        """
        self.model = model
        self.device = device
        self.distance_cutoff = distance_cutoff
        self.config = config or {}
        self.use_pbc = use_pbc
        self._neighbor_list = NeighborList(cutoff=distance_cutoff, full_list=True)

    @classmethod
    @classmethod
    def from_pretrained(
        cls,
        device: str = None,
        use_pbc: bool = True,
    ) -> "COTAR":
        """Load the bundled demonstration model.

        Args:
            device: Device to use ('cpu', 'cuda', or None for auto-detect)
            use_pbc: Whether to use periodic boundary conditions for dict input
                containing ``cell`` and ``pbc`` (default: True)

        Returns:
            COTAR instance

        Example:
            >>> from cotar import COTAR
            >>> model = COTAR.from_pretrained()
            >>> result = model.predict(mol)
        """
        from pathlib import Path
        import cotar

        package_dir = Path(cotar.__file__).parent
        checkpoint_path = package_dir / "pretrained" / "default_model.pt"
        return cls.from_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device,
            use_pbc=use_pbc,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: str = None,
        use_pbc: bool = True,
    ) -> "COTAR":
        """Load COTAR from a checkpoint containing weights and configuration.

        Args:
            checkpoint_path: Path to model checkpoint (.pt file)
            device: Device to use ('cpu', 'cuda', or None for auto-detect)
            use_pbc: Whether to use periodic boundary conditions for dict input
                containing ``cell`` and ``pbc`` (default: True)

        Returns:
            COTAR instance
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        device_obj = torch.device(device)

        checkpoint = torch.load(
            checkpoint_path, map_location=device_obj, weights_only=True
        )
        if (
            not isinstance(checkpoint, dict)
            or not {"config", "state_dict"} <= checkpoint.keys()
        ):
            raise ValueError("checkpoint must contain 'config' and 'state_dict'")
        config = checkpoint["config"]
        state_dict = checkpoint["state_dict"]
        model_config = config.get(
            "model", config
        )  # Support both old and new config format

        # Create model
        model = BondPredictionModel(
            in_node_nf=const.N_ATOM_TYPES,
            in_edge_nf=1,
            hidden_nf=model_config.get("hidden_nf", config.get("hidden_nf", 64)),
            out_edge_nf=const.N_RDBOND_TYPES,
            n_layers=model_config.get("n_layers", config.get("n_layers", 4)),
            activation=model_config.get("activation", "silu"),
            n_attention_heads=model_config.get("n_attention_heads", 4),
            predict_atom_props=model_config.get("predict_atom_props", False),
            vdw_prior_scale=model_config.get("vdw_prior", {}).get("scale", 0.0),
            vdw_prior_learnable=model_config.get("vdw_prior", {}).get(
                "learnable", False
            ),
            device=device_obj,
        )

        model.load_state_dict(state_dict)
        model = model.to(device_obj)
        model.eval()

        # Get distance_cutoff (can be in data section or at root level)
        distance_cutoff = config.get("data", {}).get(
            "distance_cutoff", config.get("distance_cutoff", 3.0)
        )

        return cls(
            model=model,
            device=device_obj,
            distance_cutoff=distance_cutoff,
            config=config,
            use_pbc=use_pbc,
        )

    def _atom_to_one_hot(self, symbol: str) -> np.ndarray:
        """Convert atom symbol to one-hot encoding."""
        one_hot = np.zeros(const.N_ATOM_TYPES)
        if symbol in const.ATOM2IDX:
            one_hot[const.ATOM2IDX[symbol]] = 1
        else:
            one_hot[0] = 1  # Default to first atom type
        return one_hot

    def _arrays_to_batch(
        self,
        positions: np.ndarray,
        symbols: list[str],
        cell: np.ndarray | None = None,
        pbc: np.ndarray | None = None,
    ) -> tuple:
        """
        Convert arrays to model input batch.

        Args:
            positions: (N, 3) positions in Angstrom
            symbols: Atom symbols
            cell: Optional (3, 3) periodic cell vectors
            pbc: Optional (3,) periodic flags

        Returns:
            Tuple of (batch dict, edge_index array)
        """
        positions = np.asarray(positions, dtype=np.float64)
        n_atoms = len(symbols)

        # Get one-hot encoding
        one_hot = np.array(
            [self._atom_to_one_hot(s) for s in symbols], dtype=np.float32
        )

        # Configure periodic boundary handling
        if self.use_pbc and cell is not None and pbc is not None:
            box = np.asarray(cell, dtype=np.float64)
            periodic = bool(np.any(np.asarray(pbc, dtype=bool)))
        else:
            # Large box for non-periodic systems
            box = np.eye(3, dtype=np.float64) * 1000.0
            periodic = False

        # Find neighbors using vesin
        src, dst, distances = self._neighbor_list.compute(
            points=positions, box=box, periodic=periodic, quantities="ijd"
        )

        n_edges = len(src)
        edge_index = np.stack([src, dst], axis=1)
        edge_attr = distances.reshape(-1, 1)

        # Create batch dict
        batch = {
            "one_hot": torch.tensor(
                one_hot, dtype=const.TORCH_FLOAT, device=self.device
            ).unsqueeze(0),
            "edge_index": torch.tensor(
                edge_index, dtype=const.TORCH_INT, device=self.device
            ).unsqueeze(0),
            "edge_attr": torch.tensor(
                edge_attr, dtype=const.TORCH_FLOAT, device=self.device
            ).unsqueeze(0),
            "node_mask": torch.ones(
                1, n_atoms, 1, dtype=const.TORCH_INT, device=self.device
            ),
            "edge_mask": torch.ones(
                1, n_edges, 1, dtype=const.TORCH_INT, device=self.device
            ),
        }

        return batch, edge_index

    def _mol_to_batch(self, mol: Chem.Mol, conformer_id: int = 0) -> tuple:
        """
        Convert RDKit Mol to model input batch.

        Args:
            mol: RDKit Mol object with conformer
            conformer_id: Conformer index to use

        Returns:
            Tuple of (batch dict, edge_index array)
        """
        conf = mol.GetConformer(conformer_id)
        n_atoms = mol.GetNumAtoms()

        # Get positions
        positions = np.asarray(
            [conf.GetAtomPosition(i) for i in range(n_atoms)], dtype=np.float64
        )
        symbols = [mol.GetAtomWithIdx(i).GetSymbol() for i in range(n_atoms)]
        return self._arrays_to_batch(
            positions=positions, symbols=symbols, cell=None, pbc=None
        )

    def predict(self, sample, conformer_id: int = 0) -> dict:
        """
        Predict bonds for an RDKit Mol object or sample dictionary.

        Args:
            sample: Either:
                - RDKit Mol object with at least one conformer
                - Dictionary with 'symbols' and 'positions' keys
                  (optionally 'cell' and 'pbc' for periodic systems)
            conformer_id: Which conformer to use (default: 0, ignored for dict input)

        Returns:
            dict with:
                - 'edge_index': (N, 2) array of atom pairs
                - 'pred_labels': (N,) array of predicted bond type indices
                - 'pred_probs': (N, 5) array of prediction probabilities
                - 'bonds': list of (atom_i, atom_j, bond_type_str) tuples
                - 'formal_charges': (N_atoms,) array of predicted formal charges (if model predicts atom props)
                - 'unpaired_electrons': (N_atoms,) array of predicted unpaired electrons (if model predicts atom props)
        """
        # Build batch directly for dict input (supports periodic systems)
        if isinstance(sample, dict):
            positions = np.asarray(sample["positions"], dtype=np.float64)
            symbols = sample["symbols"]
            cell = sample.get("cell")
            pbc = sample.get("pbc")
            batch, edge_index = self._arrays_to_batch(
                positions=positions,
                symbols=symbols,
                cell=cell,
                pbc=pbc,
            )
        else:
            batch, edge_index = self._mol_to_batch(sample, conformer_id)

        self.model.eval()
        with torch.no_grad():
            output = self.model(batch, return_atom_props=True)

        if isinstance(output, dict):
            edge_pred = output["edge_pred"][0]  # Remove batch dim
            formal_charges = output["formal_charge"][0].cpu().numpy()
            unpaired_electrons = output["unpaired_electrons"][0].cpu().numpy()
        else:
            edge_pred = output[0]  # Remove batch dim
            formal_charges = None
            unpaired_electrons = None

        pred_probs = torch.softmax(edge_pred, dim=-1).cpu().numpy()
        pred_labels = edge_pred.argmax(dim=-1).cpu().numpy()

        # Convert to bond list (excluding NoBond predictions)
        bonds = []
        seen_pairs = set()
        for idx, (i, j) in enumerate(edge_index):
            bond_type_idx = pred_labels[idx]
            if bond_type_idx < 4:  # Not NoBond
                pair = (min(i, j), max(i, j))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    bonds.append((int(i), int(j), const.IDX2BOND_STR[bond_type_idx]))

        result = {
            "edge_index": edge_index,
            "pred_labels": pred_labels,
            "pred_probs": pred_probs,
            "bonds": bonds,
        }
        if formal_charges is not None:
            result["formal_charges"] = formal_charges
        if unpaired_electrons is not None:
            result["unpaired_electrons"] = unpaired_electrons
        return result

    def update_bonds(self, mol: Chem.Mol, conformer_id: int = 0) -> Chem.Mol:
        """
        Predict bonds and return a new Mol with updated bonds.

        Args:
            mol: RDKit Mol object with at least one conformer
            conformer_id: Which conformer to use (default: 0)

        Returns:
            New RDKit Mol object with predicted bonds
        """
        result = self.predict(mol, conformer_id)

        # Create editable mol
        rw_mol = Chem.RWMol(mol)

        # Remove all existing bonds
        bonds_to_remove = [
            (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in rw_mol.GetBonds()
        ]
        for i, j in bonds_to_remove:
            rw_mol.RemoveBond(i, j)

        # Add predicted bonds
        for i, j, bond_type_str in result["bonds"]:
            bond_type = const.IDX2RDBOND[const.BOND_STR2IDX[bond_type_str]]
            rw_mol.AddBond(i, j, bond_type)

        return rw_mol.GetMol()

    def __repr__(self) -> str:
        return f"COTAR(device={self.device}, distance_cutoff={self.distance_cutoff})"
