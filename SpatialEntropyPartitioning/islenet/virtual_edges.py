"""Virtual edges (Section 3.2.3, Eqs. 8 to 11).

Key nodes   K_i = TopK(PageRank(G_i), k_i),  k_i = max(2, ceil(0.1 |V_i|))     Eq. (8)
Attention   W   = softmax(H_K H_K^T / D)                                        Eq. (9)
Edge state  h_b = MLP(flatten(W H_K)),  MLP: R^{nD} -> R^{D_b}, 2 layers, ReLU  Eq. (10)
Residual    H^enh = H + beta * sum_b P_b Proj(h_b),  Proj: R^{D_b} -> R^D       Eq. (11)

Two edge types:
  * intra-subgraph: the top-2 key nodes of G_i (n = 2), M edges
  * inter-subgraph: the top-3 key nodes of G_i and of G_j (n = 6), C(M, 2) edges
Total |B| = M + C(M, 2).

P_b (which nodes receive the message of edge b). The paper describes P_b as
mapping edge b "to its connected nodes". Three readings are supported:
  * "subgraph" (default): every node of the subgraph(s) the edge connects
  * "keynodes": the key nodes K_i of the connected subgraph(s)
  * "endpoints": only the n endpoint nodes of the edge
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn


def pagerank(adj: np.ndarray, alpha: float = 0.85, tol: float = 1e-10, max_iter: int = 1000) -> np.ndarray:
    """Standard power-iteration PageRank with damping alpha (dangling nodes -> uniform)."""
    a = (np.asarray(adj, dtype=np.float64) != 0).astype(np.float64)
    a = np.maximum(a, a.T)
    np.fill_diagonal(a, 0.0)
    n = a.shape[0]
    if n == 0:
        return np.zeros(0)
    out_deg = a.sum(1)
    dangling = out_deg == 0
    trans = np.divide(a, out_deg[:, None], out=np.zeros_like(a), where=out_deg[:, None] > 0)
    p = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        p_new = alpha * (trans.T @ p + p[dangling].sum() / n) + (1.0 - alpha) / n
        if np.abs(p_new - p).sum() < tol:
            p = p_new
            break
        p = p_new
    return p / p.sum()


def select_key_nodes(adj_sub: np.ndarray, alpha: float = 0.85, ratio: float = 0.1, min_k: int = 2) -> np.ndarray:
    """Eq. (8): local indices of the top-k_i PageRank nodes, sorted by decreasing score.

    Ties are broken by the smaller local index so that the selection is deterministic.
    """
    n = adj_sub.shape[0]
    k = min(n, max(min_k, math.ceil(ratio * n)))
    p = pagerank(adj_sub, alpha)
    order = np.lexsort((np.arange(n), -p))
    return order[:k]


@dataclass
class VirtualEdgeSpec:
    """Static description of one virtual edge b."""

    kind: str                  # "intra" or "inter"
    subgraphs: tuple           # (i,) or (i, j)
    endpoints: np.ndarray      # global node ids K_b (n of them)
    receivers: np.ndarray      # global node ids with P_b = 1


class VirtualEdge(nn.Module):
    """One virtual edge: scaled dot-product attention over its key nodes + MLP (Eqs. 9 and 10)."""

    def __init__(self, n_nodes: int, dim: int, edge_dim: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or edge_dim
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(n_nodes * dim, hidden), nn.ReLU(), nn.Linear(hidden, edge_dim))

    def forward(self, h_k: torch.Tensor) -> torch.Tensor:        # h_k: (B, n, D)
        w = torch.softmax(h_k @ h_k.transpose(1, 2) / self.dim, dim=-1)   # Eq. (9), scaled by D
        return self.mlp((w @ h_k).flatten(1))                              # Eq. (10)


def build_virtual_edge_specs(
    parts: Sequence[np.ndarray],
    key_nodes: Sequence[np.ndarray],
    n_intra: int = 2,
    n_inter: int = 3,
    receivers: str = "subgraph",
    key_sets: Sequence[np.ndarray] | None = None,
) -> List[VirtualEdgeSpec]:
    """Construct the M intra-subgraph and C(M, 2) inter-subgraph virtual edges.

    `key_nodes[i]` holds global ids of subgraph i sorted by decreasing PageRank;
    the first n_intra / n_inter of them become edge endpoints. `key_sets[i]` is
    K_i from Eq. (8), used when receivers == "keynodes" (defaults to key_nodes).
    """
    key_sets = key_nodes if key_sets is None else key_sets

    def recv(idx):
        if receivers == "subgraph":
            return np.concatenate([parts[i] for i in idx])
        if receivers == "keynodes":
            return np.concatenate([key_sets[i] for i in idx])
        if receivers == "endpoints":
            return None
        raise ValueError("receivers must be 'subgraph', 'keynodes' or 'endpoints'")

    specs = []
    for i in range(len(parts)):
        ep = np.asarray(key_nodes[i][:n_intra])
        r = recv((i,))
        specs.append(VirtualEdgeSpec("intra", (i,), ep, ep if r is None else r))
    for i, j in combinations(range(len(parts)), 2):
        ep = np.concatenate([key_nodes[i][:n_inter], key_nodes[j][:n_inter]])
        r = recv((i, j))
        specs.append(VirtualEdgeSpec("inter", (i, j), ep, ep if r is None else r))
    return specs


class VirtualEdgeLayer(nn.Module):
    """The set B of virtual edges plus the residual aggregation of Eq. (11).

    Operates on H in R^{B x N_active x D} where rows follow `node_order`
    (global ids of the active nodes).
    """

    def __init__(self, specs: Sequence[VirtualEdgeSpec], node_order: np.ndarray, dim: int,
                 edge_dim: int = 32, beta: float = 0.1):
        super().__init__()
        self.specs = list(specs)
        self.beta = beta
        pos: Dict[int, int] = {int(g): r for r, g in enumerate(node_order)}
        self.edges = nn.ModuleList([VirtualEdge(len(s.endpoints), dim, edge_dim) for s in self.specs])
        self.projs = nn.ModuleList([nn.Linear(edge_dim, dim) for _ in self.specs])
        p = torch.zeros(len(node_order), len(self.specs))
        for b, s in enumerate(self.specs):
            p[[pos[int(g)] for g in s.receivers], b] = 1.0
            self.register_buffer(f"_ep{b}", torch.tensor([pos[int(g)] for g in s.endpoints], dtype=torch.long))
        self.register_buffer("P", p)                                     # (N, |B|), columns are P_b

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if not self.specs:
            return h
        msgs = [proj(edge(h[:, getattr(self, f"_ep{b}")]))
                for b, (edge, proj) in enumerate(zip(self.edges, self.projs))]
        msgs = torch.stack(msgs, dim=1)                                  # (B, |B|, D)
        return h + self.beta * torch.einsum("nb,kbd->knd", self.P, msgs)   # Eq. (11)

    def l2_penalty(self) -> torch.Tensor:
        """||W_ve||_2^2 over all virtual-edge weight matrices (Eq. 13)."""
        return sum((p ** 2).sum() for name, p in self.named_parameters() if name.endswith("weight"))
