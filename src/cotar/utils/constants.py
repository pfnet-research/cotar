"""
Constants for cotar package.

Usage:
    from cotar.utils import constants as const

    const.Torch.FLOAT          # torch.float32
    const.Atom.ALLOWED_TYPES   # ['H', 'C', 'O', ...]
    const.Atom.N_TYPES         # 10
    const.Bond.NOBOND_IDX      # 4
    const.Bond.TYPE_NAMES      # ['Single', 'Double', ...]
"""

import torch
from rdkit import Chem


def _generate_mappings(items_list):
    """Generate bidirectional mappings for a list of items."""
    item2idx = {item: idx for idx, item in enumerate(items_list)}
    idx2item = {idx: item for idx, item in enumerate(items_list)}
    return item2idx, idx2item


class Torch:
    """PyTorch type configurations."""
    FLOAT = torch.float32
    INT = torch.int32


# =============================================================================
# Atom Configuration (single source of truth)
# =============================================================================

ATOM_CONFIG = {
    "H": {
        "valence": 1,
        "formal_charges": {0: [-1, 0, 1], 1: [0]},
    },
    "C": {
        "valence": 4,
        "formal_charges": {0: [-4, -3, -2, -1, 0, 1, 2, 3, 4], 1: [-3, -2, -1, 0, 1, 2, 3]},
    },
    "O": {
        "valence": 2,
        "formal_charges": {0: [-2, -1, 0, 1], 1: [-1, 0, 1]},
    },
}


class Atom:
    """Atom-related constants and properties."""

    # Configuration (single source of truth)
    CONFIG = ATOM_CONFIG

    # Allowed atom types (order matters for indexing)
    ALLOWED_TYPES = list(ATOM_CONFIG.keys())
    N_TYPES = len(ALLOWED_TYPES)

    # Atom to index mappings
    ATOM2IDX, IDX2ATOM = _generate_mappings(ALLOWED_TYPES)

    # Convenience accessors (derived from CONFIG)
    STANDARD_VALENCE = {k: v["valence"] for k, v in ATOM_CONFIG.items()}
    ALLOWED_FORMAL_CHARGES = {k: v["formal_charges"] for k, v in ATOM_CONFIG.items()}


# =============================================================================
# Bond Configuration (single source of truth)
# =============================================================================

BOND_CONFIG = {
    "Single": {
        "idx": 0,
        "str_key": "SINGLE",
        "order": 1.0,
        "rdkit_type": Chem.rdchem.BondType.SINGLE,
    },
    "Double": {
        "idx": 1,
        "str_key": "DOUBLE",
        "order": 2.0,
        "rdkit_type": Chem.rdchem.BondType.DOUBLE,
    },
    "Triple": {
        "idx": 2,
        "str_key": "TRIPLE",
        "order": 3.0,
        "rdkit_type": Chem.rdchem.BondType.TRIPLE,
    },
    "Aromatic": {
        "idx": 3,
        "str_key": "AROMATIC",
        "order": 1.5,
        "rdkit_type": Chem.rdchem.BondType.AROMATIC,
    },
    "NoBond": {
        "idx": 4,
        "str_key": "NO_BOND",
        "order": 0.0,
        "rdkit_type": None,
    },
}


class Bond:
    """Bond-related constants."""

    # Configuration (single source of truth)
    CONFIG = BOND_CONFIG

    # Bond type names (order matters)
    TYPE_NAMES = list(BOND_CONFIG.keys())
    N_TYPES = len(TYPE_NAMES)

    # Index constants (derived from CONFIG)
    SINGLE_IDX = BOND_CONFIG["Single"]["idx"]
    DOUBLE_IDX = BOND_CONFIG["Double"]["idx"]
    TRIPLE_IDX = BOND_CONFIG["Triple"]["idx"]
    AROMATIC_IDX = BOND_CONFIG["Aromatic"]["idx"]
    NOBOND_IDX = BOND_CONFIG["NoBond"]["idx"]

    # Convenience mappings (derived from CONFIG)
    STR2IDX = {v["str_key"]: v["idx"] for v in BOND_CONFIG.values()}
    IDX2STR = {v["idx"]: v["str_key"] for v in BOND_CONFIG.values()}

    # RDKit BondType mapping (excluding NoBond)
    RDBOND2IDX = {v["rdkit_type"]: v["idx"] for k, v in BOND_CONFIG.items() if v["rdkit_type"] is not None}
    IDX2RDBOND = {v["idx"]: v["rdkit_type"] for k, v in BOND_CONFIG.items() if v["rdkit_type"] is not None}

    # String to RDKit BondType mapping
    STR2RDKIT = {v["str_key"]: v["rdkit_type"] for k, v in BOND_CONFIG.items() if v["rdkit_type"] is not None}

    # Bond orders as list (for tensor creation)
    ORDERS = [BOND_CONFIG[name]["order"] for name in TYPE_NAMES]


class FormalCharge:
    """Formal charge classification constants."""

    MIN = -6
    MAX = 6
    N_CLASSES = MAX - MIN + 1  # 13 classes
    N_UNPAIRED_CLASSES = 2     # 0 or 1


class VdW:
    """Van der Waals radius related constants."""

    DEFAULT_RADIUS = 1.70        # Default vdW radius for unknown atoms (in Angstroms)
    DEFAULT_FRACTION = 0.6       # Default vdW fraction for bond detection (60% of sum of radii)

    # Pre-computed vdW radii (Angstroms) - eliminates expensive mendeleev import
    _RADII_CACHE = {
        "H": 1.1000, "C": 1.7000, "O": 1.5200,
    }

    @classmethod
    def get_radius(cls, symbol: str) -> float:
        """
        Get vdW radius for an atom symbol.

        Args:
            symbol: Atomic symbol (e.g., 'C', 'H', 'O')

        Returns:
            vdW radius in Angstroms
        """
        return cls._RADII_CACHE.get(symbol, cls.DEFAULT_RADIUS)


class Tensors:
    """Pre-computed tensors for efficient lookup."""

    # vdW radii tensor (indexed by Atom.ATOM2IDX), used by the vdW prior.
    VDW_RADII = torch.tensor(
        [VdW.get_radius(atom) for atom in Atom.ALLOWED_TYPES],
        dtype=Torch.FLOAT
    )

    @classmethod
    def get_allowed_charge_mask(cls) -> torch.Tensor:
        """
        Build allowed charge mask tensor.

        Returns:
            Tensor of shape [n_atom_types, n_unpaired_classes, n_charge_classes]
            where 1.0 = allowed, 0.0 = not allowed
        """
        mask = torch.zeros(
            Atom.N_TYPES,
            FormalCharge.N_UNPAIRED_CLASSES,
            FormalCharge.N_CLASSES
        )
        for atom_idx, atom in enumerate(Atom.ALLOWED_TYPES):
            for n_unpaired in range(FormalCharge.N_UNPAIRED_CLASSES):
                allowed = Atom.ALLOWED_FORMAL_CHARGES.get(atom, {}).get(n_unpaired, [0])
                for charge in allowed:
                    if FormalCharge.MIN <= charge <= FormalCharge.MAX:
                        charge_idx = charge - FormalCharge.MIN
                        mask[atom_idx, n_unpaired, charge_idx] = 1.0
        return mask


# Pre-compute commonly used tensors
ALLOWED_CHARGE_MASK = Tensors.get_allowed_charge_mask()


# =============================================================================
# Module-level aliases
# =============================================================================

# Torch types
TORCH_FLOAT = Torch.FLOAT
TORCH_INT = Torch.INT

# Atom constants
ALLOWED_ATOM_TYPES = Atom.ALLOWED_TYPES
ATOM2IDX = Atom.ATOM2IDX
IDX2ATOM = Atom.IDX2ATOM
N_ATOM_TYPES = Atom.N_TYPES

# Bond constants
BOND_TYPE_NAMES = Bond.TYPE_NAMES
N_BOND_TYPES = Bond.N_TYPES
N_RDBOND_TYPES = Bond.N_TYPES
BOND_STR2IDX = Bond.STR2IDX
IDX2BOND_STR = Bond.IDX2STR
IDX2RDBOND = Bond.IDX2RDBOND
NOBOND_IDX = Bond.NOBOND_IDX

# Formal charge constants
FORMAL_CHARGE_MIN = FormalCharge.MIN
FORMAL_CHARGE_MAX = FormalCharge.MAX
N_FORMAL_CHARGE_CLASSES = FormalCharge.N_CLASSES
N_UNPAIRED_CLASSES = FormalCharge.N_UNPAIRED_CLASSES

# VdW constants
DEFAULT_VDW_RADIUS = VdW.DEFAULT_RADIUS
DEFAULT_VDW_FRACTION = VdW.DEFAULT_FRACTION
get_vdw_radius = VdW.get_radius

# Tensors
VDW_RADII_TENSOR = Tensors.VDW_RADII
