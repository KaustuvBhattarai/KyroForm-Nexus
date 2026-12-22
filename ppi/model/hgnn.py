"""Heterogeneous GraphSAGE for bipartite human<->microbe link prediction.

Implemented directly on torch sparse scatter ops rather than pulling in torch-geometric: the graph
is bipartite with one edge type, so aggregation is two index_add_ calls.

The audited predecessor of this project passed an EMPTY edge index to its model at inference, which
made the network mathematically identical to an MLP while still being described as a graph model.
Here the graph-free variant is an explicit, named ablation (`MLPEncoder`) so the comparison is
reported rather than discovered.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def bipartite_mean(x_src, dst_idx, src_idx, n_dst):
    """Mean of source-node features over each destination node's neighbours."""
    agg = torch.zeros(n_dst, x_src.size(1), device=x_src.device, dtype=x_src.dtype)
    agg.index_add_(0, dst_idx, x_src[src_idx])
    deg = torch.zeros(n_dst, device=x_src.device, dtype=x_src.dtype)
    deg.index_add_(0, dst_idx, torch.ones_like(dst_idx, dtype=x_src.dtype))
    return agg / deg.clamp(min=1).unsqueeze(1)


class SAGELayer(nn.Module):
    """One GraphSAGE layer over a bipartite graph, with separate weights per node type."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.self_h = nn.Linear(d_in, d_out)
        self.neigh_h = nn.Linear(d_in, d_out)
        self.self_m = nn.Linear(d_in, d_out)
        self.neigh_m = nn.Linear(d_in, d_out)

    def forward(self, x_h, x_m, h_idx, m_idx):
        n_h, n_m = x_h.size(0), x_m.size(0)
        agg_h = bipartite_mean(x_m, h_idx, m_idx, n_h)   # microbes -> humans
        agg_m = bipartite_mean(x_h, m_idx, h_idx, n_m)   # humans -> microbes
        return (self.self_h(x_h) + self.neigh_h(agg_h),
                self.self_m(x_m) + self.neigh_m(agg_m))


class HeteroSAGE(nn.Module):
    def __init__(self, d_in, d_hidden=128, layers=2, dropout=0.3):
        super().__init__()
        dims = [d_in] + [d_hidden] * layers
        self.layers = nn.ModuleList(SAGELayer(dims[i], dims[i + 1]) for i in range(layers))
        self.dropout = dropout

    def forward(self, x_h, x_m, h_idx, m_idx):
        for i, layer in enumerate(self.layers):
            x_h, x_m = layer(x_h, x_m, h_idx, m_idx)
            if i < len(self.layers) - 1:
                x_h, x_m = F.relu(x_h), F.relu(x_m)
                x_h = F.dropout(x_h, self.dropout, self.training)
                x_m = F.dropout(x_m, self.dropout, self.training)
        return x_h, x_m


class MLPEncoder(nn.Module):
    """The ablation: identical capacity, no message passing. Ignores the edge index entirely."""

    def __init__(self, d_in, d_hidden=128, layers=2, dropout=0.3):
        super().__init__()
        def stack():
            mods, d = [], d_in
            for _ in range(layers):
                mods += [nn.Linear(d, d_hidden), nn.ReLU(), nn.Dropout(dropout)]
                d = d_hidden
            return nn.Sequential(*mods[:-2])
        self.enc_h, self.enc_m = stack(), stack()

    def forward(self, x_h, x_m, h_idx, m_idx):
        return self.enc_h(x_h), self.enc_m(x_m)


class LinkPredictor(nn.Module):
    """Encoder + a decoder on [h_u, h_v, h_u * h_v]."""

    def __init__(self, encoder, d_hidden=128):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(3 * d_hidden, d_hidden), nn.ReLU(), nn.Linear(d_hidden, 1))

    def forward(self, x_h, x_m, graph_h, graph_m, pair_h, pair_m):
        """graph_* are the message-passing edges; pair_* are the pairs being scored.

        These are separate arguments on purpose. Passing held-out pairs as graph edges is the
        leakage this project's predecessor shipped; keeping them distinct makes it a visible
        mistake rather than an invisible one.
        """
        zh, zm = self.encoder(x_h, x_m, graph_h, graph_m)
        u, v = zh[pair_h], zm[pair_m]
        return self.head(torch.cat([u, v, u * v], dim=1)).squeeze(-1)
