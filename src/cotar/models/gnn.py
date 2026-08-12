import torch
import torch.nn as nn


def unsorted_segment_softmax(logits, segment_ids, num_segments):
    """Softmax over segments (attention weights per target node)."""
    original_dtype = logits.dtype
    logits_f32 = logits.float()

    max_per_segment = torch.full((num_segments,), float('-inf'), device=logits.device, dtype=torch.float32)
    max_per_segment.scatter_reduce_(0, segment_ids, logits_f32, reduce='amax', include_self=False)
    max_per_segment = torch.clamp(max_per_segment, min=-1e10)

    logits_shifted = logits_f32 - max_per_segment[segment_ids]
    exp_logits = torch.exp(logits_shifted)

    sum_exp = torch.zeros(num_segments, device=logits.device, dtype=torch.float32)
    sum_exp.scatter_add_(0, segment_ids, exp_logits)

    attention_weights = exp_logits / (sum_exp[segment_ids] + 1e-10)
    return attention_weights.to(original_dtype)


class GCL(nn.Module):
    def __init__(
        self,
        in_node_dim,
        out_node_dim,
        in_edge_dim,
        out_edge_dim,
        hidden_dim,
        edge_att_dim,
        node_att_dim,
        activation,
        n_attention_heads=4,
    ):
        super().__init__()

        self.n_attention_heads = n_attention_heads

        self.edge_mlp = nn.Sequential(
            nn.Linear(in_node_dim * 2 + in_edge_dim + edge_att_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            activation,
            nn.Linear(hidden_dim, out_edge_dim),
        )

        self.node_mlp = nn.Sequential(
            nn.Linear(out_edge_dim + in_node_dim + node_att_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            activation,
            nn.Linear(hidden_dim, out_node_dim),
        )

        # Multi-head attention aggregation (GAT-style).
        self.attention_mlp = nn.Sequential(
            nn.Linear(out_edge_dim, hidden_dim),
            activation,
            nn.Linear(hidden_dim, n_attention_heads),
        )
        self.attention_head_combine = nn.Linear(out_edge_dim * n_attention_heads, out_edge_dim)

    def edge_model(self, source, target, edge_feat, edge_attr, edge_mask):
        out = torch.cat([source, target, edge_feat, edge_attr], dim=1)
        out = edge_feat + self.edge_mlp(out)
        if edge_mask is not None:
            out = out * edge_mask
        return out

    def node_model(self, h, edge_index, edge_feat, node_mask, edge_mask=None):
        row = edge_index[0]
        num_nodes = h.size(0)

        attn_logits = self.attention_mlp(edge_feat)  # [n_edges, n_heads]
        if edge_mask is not None:
            edge_mask_flat = edge_mask.squeeze(-1)
            attn_logits = attn_logits.masked_fill(~edge_mask_flat.bool().unsqueeze(-1), float('-inf'))

        head_outputs = []
        for head_idx in range(self.n_attention_heads):
            attn_weights = unsorted_segment_softmax(attn_logits[:, head_idx], row, num_nodes)
            weighted_feat = (edge_feat * attn_weights.unsqueeze(-1)).float()
            agg_head = torch.zeros(num_nodes, edge_feat.size(1), device=edge_feat.device, dtype=torch.float32)
            agg_head.scatter_add_(0, row.unsqueeze(-1).expand(-1, edge_feat.size(1)), weighted_feat)
            head_outputs.append(agg_head.to(edge_feat.dtype))

        agg = torch.cat(head_outputs, dim=-1)
        agg = self.attention_head_combine(agg)

        agg = torch.cat([h, agg], dim=1)
        out = h + self.node_mlp(agg)
        if node_mask is not None:
            out = out * node_mask
        return out

    def forward(self, h, edge_index, edge_feat, edge_attr, node_mask=None, edge_mask=None):
        row, col = edge_index
        edge_feat = self.edge_model(h[row], h[col], edge_feat, edge_attr, edge_mask)
        h = self.node_model(h, edge_index, edge_feat, node_mask, edge_mask=edge_mask)
        return h, edge_feat


def merge_edges(edge_index, edge_attr, edge_mask, node_mask):
    n_feats = edge_attr.shape[-1]

    n_nodes = node_mask.squeeze(-1).sum(1).long()
    total_nodes = n_nodes.sum()
    n_nodes_cumsum = torch.cumsum(n_nodes, dim=0)
    n_nodes_offset = torch.cat([torch.zeros(1, dtype=n_nodes_cumsum.dtype, device=n_nodes_cumsum.device), n_nodes_cumsum[:-1]])
    n_nodes_offset = n_nodes_offset.view(-1, 1, 1)

    edge_index = edge_index.long() + n_nodes_offset
    edge_index = edge_index.view(-1, 2)
    edge_index = torch.clamp(edge_index, 0, total_nodes - 1)
    edge_index = edge_index.t()
    edge_attr = edge_attr.view(-1, n_feats)
    edge_mask = edge_mask.view(-1, 1)

    return edge_index, edge_attr, edge_mask


class GNN(nn.Module):
    def __init__(
        self,
        in_node_nf,
        in_edge_nf,
        hidden_nf,
        out_edge_nf=0,
        out_node_nf=0,
        device='cpu',
        activation=nn.SiLU(),
        n_layers=3,
        n_attention_heads=4,
    ):
        super().__init__()

        self.in_node_nf = in_node_nf
        self.in_edge_nf = in_edge_nf
        self.hidden_nf = hidden_nf
        self.out_node_nf = out_node_nf
        self.out_edge_nf = out_edge_nf
        self.edge_att_dim = in_edge_nf
        self.node_att_dim = 0
        self.device = device
        self.n_layers = n_layers
        self.n_attention_heads = n_attention_heads

        self.embedding_node = nn.Linear(in_node_nf, self.hidden_nf)
        self.embedding_edge = nn.Linear(in_edge_nf, self.hidden_nf)

        if out_node_nf != 0:
            self.embedding_node_out = nn.Linear(self.hidden_nf, out_node_nf)
        if out_edge_nf != 0:
            self.embedding_edge_out = nn.Linear(self.hidden_nf, out_edge_nf)

        for i in range(n_layers):
            self.add_module(
                f"gcl_{i}",
                GCL(
                    in_node_dim=self.hidden_nf,
                    out_node_dim=self.hidden_nf,
                    in_edge_dim=self.hidden_nf,
                    out_edge_dim=self.hidden_nf,
                    hidden_dim=self.hidden_nf,
                    edge_att_dim=self.edge_att_dim,
                    node_att_dim=self.node_att_dim,
                    activation=activation,
                    n_attention_heads=n_attention_heads,
                )
            )

        if torch.cuda.is_available():
            self.to(self.device)
        else:
            self.to('cpu')

    def forward(self, h, edge_index, edge_attr, node_mask, edge_mask):
        batch_size, _, _ = h.shape
        h = h.view(-1, self.in_node_nf)
        edge_index, edge_attr, edge_mask = merge_edges(edge_index, edge_attr, edge_mask, node_mask)
        node_mask = node_mask.view(-1, 1)
        edge_mask = edge_mask.view(-1, 1)

        h = self.embedding_node(h)
        edge_feat = self.embedding_edge(edge_attr)

        for i in range(self.n_layers):
            h, edge_feat = self._modules[f"gcl_{i}"](
                h, edge_index, edge_feat,
                edge_attr=edge_attr,
                node_mask=node_mask,
                edge_mask=edge_mask,
            )

        h = h * node_mask
        edge_feat = edge_feat * edge_mask

        if self.out_node_nf != 0:
            h = self.embedding_node_out(h)
            h = h.view(batch_size, -1, self.out_node_nf)
        if self.out_edge_nf != 0:
            edge_feat = self.embedding_edge_out(edge_feat)
            edge_feat = edge_feat.view(batch_size, -1, self.out_edge_nf)

        return h, edge_feat
