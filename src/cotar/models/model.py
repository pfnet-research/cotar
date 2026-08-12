import torch
import torch.nn as nn
import torch.nn.functional as F

from cotar.models.gnn import GNN
from cotar.utils import constants as const


class BondPredictionModel(nn.Module):
    """Core bond prediction model.

    Predicts bond types from molecular geometry with a learnable van der Waals
    prior and, optionally, per-atom formal charge / unpaired-electron heads with
    charge conservation.
    """

    # Fixed vdW ratio threshold (ratio < fraction -> likely bonded).
    VDW_PRIOR_FRACTION = 0.6

    def __init__(
        self,
        in_node_nf,
        in_edge_nf,
        hidden_nf,
        out_edge_nf,
        n_layers,
        activation='silu',
        device='cpu',
        vdw_prior_scale=0.0,
        vdw_prior_learnable=False,
        n_attention_heads=4,
        predict_atom_props=True,
    ):
        super().__init__()

        self.in_node_nf = in_node_nf
        self.in_edge_nf = in_edge_nf
        self.hidden_nf = hidden_nf
        self.out_edge_nf = out_edge_nf
        self.predict_atom_props = predict_atom_props

        # vdW radius lookup, needed for the vdW prior.
        if vdw_prior_scale > 0:
            self.register_buffer('vdw_radius', const.VDW_RADII_TENSOR.clone())

        # vdW prior parameters.
        if vdw_prior_learnable:
            self.vdw_prior_scale = nn.Parameter(torch.tensor(vdw_prior_scale))
            self.vdw_fraction = nn.Parameter(torch.tensor(self.VDW_PRIOR_FRACTION))
        else:
            self.register_buffer('vdw_prior_scale', torch.tensor(vdw_prior_scale))
            self.register_buffer('vdw_fraction', torch.tensor(self.VDW_PRIOR_FRACTION))
        self.register_buffer('vdw_steepness', torch.tensor(20.0))

        activation_fn = nn.SiLU()

        self.out_node_nf = hidden_nf if predict_atom_props else 0
        self.gnn = GNN(
            in_node_nf=in_node_nf,
            in_edge_nf=in_edge_nf,
            hidden_nf=hidden_nf,
            out_node_nf=self.out_node_nf,
            out_edge_nf=out_edge_nf,
            n_layers=n_layers,
            activation=activation_fn,
            device=device,
            n_attention_heads=n_attention_heads,
        )

        # Per-atom property heads (formal charge + unpaired electrons).
        if predict_atom_props:
            self.n_formal_charge_classes = const.N_FORMAL_CHARGE_CLASSES
            self.formal_charge_min = const.FORMAL_CHARGE_MIN
            self.formal_charge_max = const.FORMAL_CHARGE_MAX
            self.formal_charge_offset = -self.formal_charge_min
            self.formal_charge_head = nn.Sequential(
                nn.Linear(hidden_nf, hidden_nf),
                activation_fn,
                nn.Linear(hidden_nf, self.n_formal_charge_classes),
            )
            self.n_unpaired_classes = const.N_UNPAIRED_CLASSES
            self.unpaired_electrons_head = nn.Sequential(
                nn.Linear(hidden_nf, hidden_nf),
                activation_fn,
                nn.Linear(hidden_nf, self.n_unpaired_classes),
            )
            self.register_buffer('allowed_charge_mask', const.ALLOWED_CHARGE_MASK)

    def forward(self, batch, return_atom_props=False):
        """Predict bond types (and, if requested, per-atom properties).

        Returns the edge-prediction logits tensor by default (used for training);
        when ``return_atom_props`` is True and the model has the atom-property
        heads, returns a dict with edge and atom-property predictions (inference).
        """
        h = batch['one_hot']
        edge_index = batch['edge_index'].to(const.TORCH_INT)
        edge_attr = batch['edge_attr']
        node_mask = batch['node_mask']
        edge_mask = batch['edge_mask']

        # Soft vdW bond indicator for the vdW prior.
        vdw_bond = None
        if self.vdw_prior_scale != 0 and hasattr(self, 'vdw_radius'):
            atom_types = h.argmax(dim=-1)
            src_idx = edge_index[:, :, 0].long()
            dst_idx = edge_index[:, :, 1].long()
            src_vdw = self.vdw_radius[torch.gather(atom_types, 1, src_idx)]
            dst_vdw = self.vdw_radius[torch.gather(atom_types, 1, dst_idx)]
            distances = edge_attr[:, :, 0]
            vdw_ratio = distances / (src_vdw + dst_vdw + 1e-8)
            vdw_bond = torch.sigmoid(-self.vdw_steepness * (vdw_ratio - self.vdw_fraction))

        h_out, edge_pred = self.gnn.forward(
            h=h,
            edge_index=edge_index,
            edge_attr=edge_attr,
            node_mask=node_mask,
            edge_mask=edge_mask,
        )

        if self.vdw_prior_scale != 0 and vdw_bond is not None:
            edge_pred = self._apply_vdw_prior(edge_pred, vdw_bond)

        if not return_atom_props or not self.predict_atom_props:
            return edge_pred

        # Per-atom properties.
        atom_types = h.argmax(dim=-1)
        node_mask_flat = node_mask.squeeze(-1)

        unpaired_electrons_logits = self.unpaired_electrons_head(h_out)
        unpaired_electrons = unpaired_electrons_logits.argmax(dim=-1)
        unpaired_electrons = unpaired_electrons * node_mask_flat.long()

        formal_charge_logits_raw = self.formal_charge_head(h_out)
        atom_type_mask = self.allowed_charge_mask[atom_types]
        unpaired_idx = unpaired_electrons.unsqueeze(-1).unsqueeze(-1)
        unpaired_idx = unpaired_idx.expand(-1, -1, -1, self.n_formal_charge_classes)
        charge_mask = atom_type_mask.gather(2, unpaired_idx).squeeze(2)
        formal_charge_logits = formal_charge_logits_raw.masked_fill(charge_mask == 0, float('-inf'))

        target_charge = batch.get('target_charge', 0)
        corrected_charges, _ = self.apply_charge_conservation(
            formal_charge_logits, node_mask, target_charge
        )
        formal_charge = self.discretize_charges(
            corrected_charges, formal_charge_logits, node_mask, target_charge
        )
        formal_charge = formal_charge * node_mask_flat.long()

        return {
            'edge_pred': edge_pred,
            'formal_charge_logits': formal_charge_logits,
            'formal_charge': formal_charge,
            'unpaired_electrons_logits': unpaired_electrons_logits,
            'unpaired_electrons': unpaired_electrons,
        }

    def _apply_vdw_prior(self, edge_pred, vdw_bond):
        """Bias edge logits toward/away from bonding using the vdW indicator."""
        _, _, n_bond_types = edge_pred.shape
        bond_bias = self.vdw_prior_scale * vdw_bond
        nobond_bias = self.vdw_prior_scale * (1 - vdw_bond)
        nobond_idx = n_bond_types - 1
        vdw_bias = bond_bias.unsqueeze(-1).expand(-1, -1, nobond_idx)
        vdw_bias = torch.cat([vdw_bias, nobond_bias.unsqueeze(-1)], dim=-1)
        return edge_pred + vdw_bias

    def apply_charge_conservation(self, charge_logits, node_mask, target_charge=0):
        """Adjust soft expected charges so they sum to the target total charge."""
        device = charge_logits.device
        batch_size, _, _ = charge_logits.shape

        if node_mask.dim() == 3:
            node_mask = node_mask.squeeze(-1)
        node_mask_float = node_mask.float()

        charge_probs = F.softmax(charge_logits, dim=-1)
        charge_values = torch.arange(
            self.formal_charge_min, self.formal_charge_max + 1,
            device=device, dtype=torch.float,
        )
        expected_charges = (charge_probs * charge_values).sum(dim=-1) * node_mask_float

        total_charge = expected_charges.sum(dim=-1)
        if isinstance(target_charge, (int, float)):
            target_charge = torch.full((batch_size,), target_charge, device=device, dtype=torch.float)
        charge_error = total_charge - target_charge

        n_valid_atoms = node_mask_float.sum(dim=-1).clamp(min=1)
        correction = charge_error.unsqueeze(-1) / n_valid_atoms.unsqueeze(-1)
        corrected_charges = expected_charges - correction * node_mask_float
        return corrected_charges, charge_probs

    def discretize_charges(self, corrected_charges, charge_logits, node_mask, target_charge=0):
        """Round soft charges to integers while keeping the total at the target."""
        device = corrected_charges.device
        batch_size, _ = corrected_charges.shape

        if node_mask.dim() == 3:
            node_mask = node_mask.squeeze(-1)

        discrete_charges = corrected_charges.round().long() * node_mask.long()
        discrete_charges = discrete_charges.clamp(self.formal_charge_min, self.formal_charge_max)

        if isinstance(target_charge, (int, float)):
            target_charge = torch.full((batch_size,), target_charge, device=device, dtype=torch.long)

        for b in range(batch_size):
            for _ in range(int(abs((discrete_charges[b] * node_mask[b].long()).sum().item() - target_charge[b].item()) + 1)):
                current_sum = (discrete_charges[b] * node_mask[b].long()).sum()
                error = current_sum - target_charge[b]
                if error == 0:
                    break
                valid_mask = node_mask[b].bool()
                if error > 0:
                    can_decrease = (discrete_charges[b] > self.formal_charge_min) & valid_mask
                    if not can_decrease.any():
                        break
                    candidates = torch.where(can_decrease)[0]
                    best_idx = candidates[discrete_charges[b, candidates].argmax()]
                    discrete_charges[b, best_idx] -= 1
                else:
                    can_increase = (discrete_charges[b] < self.formal_charge_max) & valid_mask
                    if not can_increase.any():
                        break
                    candidates = torch.where(can_increase)[0]
                    best_idx = candidates[discrete_charges[b, candidates].argmin()]
                    discrete_charges[b, best_idx] += 1

        return discrete_charges

    def compute_loss(self, edge_pred, edge_true, edge_mask, class_weight=None, focal_gamma=0.0):
        """
        Cross-entropy loss over bond types, with optional class weights and focal loss.

        Args:
            edge_pred: [batch, n_edges, n_bond_types] predicted logits
            edge_true: [batch, n_edges, n_bond_types] one-hot true labels
            edge_mask: [batch, n_edges, 1] valid-edge mask
            class_weight: optional [n_bond_types] class weights for imbalance
            focal_gamma: focal-loss gamma (0 = standard cross-entropy)

        Returns:
            loss, fn_rate, fp_rate, perfect_match_rate
        """
        batch_size, n_bonds, n_bond_types = edge_pred.shape
        edge_pred_flat = edge_pred.view(batch_size * n_bonds, n_bond_types)
        edge_true_flat = edge_true.view(batch_size * n_bonds, n_bond_types)
        edge_mask_flat = edge_mask.view(batch_size * n_bonds)

        edge_true_idx = edge_true_flat.argmax(dim=-1).long()

        probs = F.softmax(edge_pred_flat, dim=-1)
        p_t = probs.gather(1, edge_true_idx.unsqueeze(1)).squeeze(1)

        if class_weight is not None:
            class_weight = class_weight.to(edge_pred.device)
            ce_loss = F.cross_entropy(edge_pred_flat, edge_true_idx, weight=class_weight, reduction='none')
        else:
            ce_loss = F.cross_entropy(edge_pred_flat, edge_true_idx, reduction='none')

        if focal_gamma > 0:
            loss = ((1 - p_t) ** focal_gamma) * ce_loss
        else:
            loss = ce_loss

        loss = (loss * edge_mask_flat).sum() / edge_mask_flat.sum()

        edge_pred_idx = torch.argmax(edge_pred_flat, dim=-1)
        nobond_idx = n_bond_types - 1

        has_bond = edge_true_idx < nobond_idx
        pred_nobond = edge_pred_idx == nobond_idx
        fn_total = has_bond.sum().item()
        fn_rate = (has_bond & pred_nobond).sum().item() / fn_total if fn_total > 0 else 0.0

        is_nobond = edge_true_idx == nobond_idx
        pred_bond = edge_pred_idx < nobond_idx
        fp_total = is_nobond.sum().item()
        fp_rate = (is_nobond & pred_bond).sum().item() / fp_total if fp_total > 0 else 0.0

        edge_mask_2d = edge_mask_flat.view(batch_size, n_bonds).bool()
        correct_per_bond = (edge_pred_idx.view(batch_size, n_bonds) == edge_true_idx.view(batch_size, n_bonds)) | ~edge_mask_2d
        perfect_match_rate = correct_per_bond.all(dim=1).float().mean().item()

        return loss, fn_rate, fp_rate, perfect_match_rate
