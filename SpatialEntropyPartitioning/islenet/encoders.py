"""Subgraph spatiotemporal encoders f_{theta_i} (Section 3.2.2, Eq. 6).

Each encoder maps X_i in R^{B x T x |V_i| x F} and an edge index E_i to
per-node predictions H_i in R^{B x |V_i| x H}: a graph convolution is applied
at every time step (spatial modelling), a GRU runs over time for every node
(temporal modelling), and a linear head outputs the H-step forecast.

Four backbones from the paper are provided, implemented with plain PyTorch
edge-list message passing (no torch_geometric dependency):
    stgcn   : GCN  (Kipf & Welling) spatial layer
    stgat   : GAT  (Velickovic et al.) spatial layer
    stgatv2 : GATv2 (Brody et al.) spatial layer
    stsage  : GraphSAGE (mean aggregator) spatial layer
"""
from __future__ import annotations


import torch
import torch.nn as nn
import torch.nn.functional as F


def _add_self_loops(edge_index: torch.Tensor, n: int) -> torch.Tensor:
    loops = torch.arange(n, device=edge_index.device).unsqueeze(0).repeat(2, 1)
    keep = edge_index[0] != edge_index[1]
    return torch.cat([edge_index[:, keep], loops], dim=1)


def _scatter_softmax(scores: torch.Tensor, dst: torch.Tensor, n: int) -> torch.Tensor:
    """Softmax of `scores` (S, E, h) over edges sharing the same destination node."""
    s, _, h = scores.shape
    idx = dst.view(1, -1, 1).expand(s, -1, h)
    smax = scores.new_full((s, n, h), float("-inf")).scatter_reduce(1, idx, scores, "amax", include_self=True)
    ex = torch.exp(scores - smax.gather(1, idx))
    denom = scores.new_zeros((s, n, h)).index_add_(1, dst, ex)
    return ex / denom.gather(1, idx).clamp_min(1e-16)


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x, edge_index):                     # x: (S, n, C)
        n = x.shape[1]
        ei = _add_self_loops(edge_index, n)
        src, dst = ei
        deg = torch.zeros(n, device=x.device).index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        dinv = deg.pow(-0.5)
        norm = (dinv[src] * dinv[dst]).view(1, -1, 1)
        xw = self.lin(x)
        out = torch.zeros_like(xw).index_add_(1, dst, xw[:, src] * norm)
        return out + self.bias


class GATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 2, v2: bool = False):
        super().__init__()
        assert out_dim % heads == 0, "hidden_dim must be divisible by heads"
        self.h, self.c, self.v2 = heads, out_dim // heads, v2
        self.lin_src = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, out_dim, bias=False) if v2 else self.lin_src
        if v2:
            self.att = nn.Parameter(torch.empty(heads, self.c))
        else:
            self.att_src = nn.Parameter(torch.empty(heads, self.c))
            self.att_dst = nn.Parameter(torch.empty(heads, self.c))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        for p in ([self.att] if v2 else [self.att_src, self.att_dst]):
            nn.init.xavier_uniform_(p)

    def forward(self, x, edge_index):
        s, n, _ = x.shape
        src, dst = _add_self_loops(edge_index, n)
        xs = self.lin_src(x).view(s, n, self.h, self.c)
        if self.v2:
            xd = self.lin_dst(x).view(s, n, self.h, self.c)
            z = F.leaky_relu(xs[:, src] + xd[:, dst], 0.2)
            scores = (z * self.att).sum(-1)
        else:
            a_s = (xs * self.att_src).sum(-1)
            a_d = (xs * self.att_dst).sum(-1)
            scores = F.leaky_relu(a_s[:, src] + a_d[:, dst], 0.2)
        alpha = _scatter_softmax(scores, dst, n)              # (S, E, h)
        out = xs.new_zeros((s, n, self.h, self.c)).index_add_(1, dst, alpha.unsqueeze(-1) * xs[:, src])
        return out.reshape(s, n, self.h * self.c) + self.bias


class SAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, edge_index):
        n = x.shape[1]
        keep = edge_index[0] != edge_index[1]
        src, dst = edge_index[:, keep]
        agg = torch.zeros_like(x).index_add_(1, dst, x[:, src])
        deg = torch.zeros(n, device=x.device).index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        agg = agg / deg.clamp_min(1.0).view(1, -1, 1)
        return self.lin_self(x) + self.lin_neigh(agg)


BACKBONES = ("stgcn", "stgat", "stgatv2", "stsage")


def make_spatial_layer(backbone: str, in_dim: int, out_dim: int, heads: int = 2) -> nn.Module:
    backbone = backbone.lower().replace("-", "").replace("_", "")
    if backbone == "stgcn":
        return GCNLayer(in_dim, out_dim)
    if backbone == "stgat":
        return GATLayer(in_dim, out_dim, heads, v2=False)
    if backbone == "stgatv2":
        return GATLayer(in_dim, out_dim, heads, v2=True)
    if backbone == "stsage":
        return SAGELayer(in_dim, out_dim)
    raise ValueError(f"unknown backbone {backbone!r}; choose from {BACKBONES}")


class STEncoder(nn.Module):
    """f_theta: (B, T, n, F), edge_index -> (B, n, H)   (Eq. 6)."""

    def __init__(self, in_dim: int, horizon: int, backbone: str = "stgcn",
                 hidden_dim: int = 64, heads: int = 2, dropout: float = 0.1):
        super().__init__()
        self.spatial = make_spatial_layer(backbone, in_dim, hidden_dim, heads)
        self.temporal = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, horizon)
        self.horizon = horizon

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        b, t, n, f = x.shape
        h = self.spatial(x.reshape(b * t, n, f), edge_index)
        h = self.dropout(F.relu(h))
        c = h.shape[-1]
        h = h.view(b, t, n, c).permute(0, 2, 1, 3).reshape(b * n, t, c)
        _, h_last = self.temporal(h)
        return self.head(h_last[-1]).view(b, n, self.horizon)
