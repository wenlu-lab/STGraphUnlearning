"""IsleNet: Island Network for Unlearning Spatiotemporal Graphs (Section 3.2)."""
from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .data import STData
from .encoders import STEncoder
from .partition import Partition, entropy_guided_partition
from .virtual_edges import VirtualEdgeLayer, build_virtual_edge_specs, select_key_nodes


@dataclass
class IsleNetConfig:
    # partitioning (Eq. 5)
    num_parts: int = 4                       # M
    eps: float = 0.1                         # bar{H}_P >= 1 - eps
    tau: float = 0.01                        # sigma^2_H <= tau
    grid_size: Tuple[int, int] = (10, 10)    # R = 100 regions
    delta: Optional[float] = None            # size tolerance
    max_rebalance_iters: int = 3
    fallback: str = "best"                   # "best" (keep spectral) or "random" (paper text)
    # encoders (Eq. 6)
    backbone: str = "stgcn"                  # stgcn | stgat | stgatv2 | stsage
    hidden_dim: int = 64
    heads: int = 2
    dropout: float = 0.1
    # virtual edges (Eqs. 8 to 11)
    pagerank_alpha: float = 0.85
    key_ratio: float = 0.1
    n_intra: int = 2
    n_inter: int = 3
    edge_dim: int = 32                       # D_b
    beta: float = 0.1
    receivers: str = "subgraph"              # subgraph | keynodes | endpoints
    # training (Eqs. 12 and 13)
    batch_size: int = 32
    lr_stage1: float = 1e-3
    lr_stage2: float = 5e-4
    ve_l2: float = 1e-4                      # lambda
    max_epochs_stage1: int = 100
    max_epochs_stage2: int = 100
    patience: int = 10
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def derive_seed(base: int, *keys) -> int:
    """Deterministic per-component seed, so a component retrained during unlearning
    is initialised exactly as it would be when training from scratch on G'."""
    return zlib.crc32(repr((base,) + keys).encode()) & 0x7FFFFFFF


class IsleNet(nn.Module):
    """M independent subgraph encoders + a decoupled virtual-edge layer.

    forward(x): x is (B, T, N_active, F) with nodes ordered as `self.node_order`
    (= [V_1; ...; V_M]); returns (B, N_active, H).
    """

    def __init__(self, cfg: IsleNetConfig, data: STData, parts: Sequence[np.ndarray],
                 partition: Optional[Partition] = None):
        super().__init__()
        self.cfg = cfg
        self.in_dim, self.horizon = data.F, data.horizon
        self.partition = partition
        self.parts: List[np.ndarray] = [np.sort(np.asarray(p, dtype=np.int64)) for p in parts]
        self.part_ids: List[int] = list(range(len(self.parts)))   # stable ids for seeding
        self.encoders = nn.ModuleList([self._new_encoder(pid) for pid in self.part_ids])
        self._edge_index: List[torch.Tensor] = [data.edge_index(p) for p in self.parts]
        self.key_nodes: List[np.ndarray] = []
        self.ve: VirtualEdgeLayer
        self.rebuild_virtual_edges(data)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_data(cls, cfg: IsleNetConfig, data: STData) -> "IsleNet":
        """Partition G with spatial-entropy-guided partitioning, then build the model."""
        coords = data.coords
        if coords is None:
            from .partition import force_directed_coords
            coords = force_directed_coords(data.adj, seed=cfg.seed)
            data.coords = coords
        part = entropy_guided_partition(
            data.adj, cfg.num_parts, coords=coords, eps=cfg.eps, tau=cfg.tau, grid_size=cfg.grid_size,
            delta=cfg.delta, max_rebalance_iters=cfg.max_rebalance_iters, fallback=cfg.fallback, seed=cfg.seed)
        return cls(cfg, data, part.parts, partition=part)

    def _new_encoder(self, pid: int) -> STEncoder:
        torch.manual_seed(derive_seed(self.cfg.seed, "encoder_init", pid))
        return STEncoder(self.in_dim, self.horizon, self.cfg.backbone, self.cfg.hidden_dim,
                         self.cfg.heads, self.cfg.dropout)

    def rebuild_virtual_edges(self, data: STData) -> None:
        """Select key nodes (Eq. 8) and (re-)initialise the virtual-edge layer B."""
        # K_i exactly as in Eq. (8). Endpoints are the top-2 / top-3 of the same PageRank
        # ranking; when k_i < 3 (|V_i| <= 20) the ranking is extended so inter-subgraph
        # edges still get 3 nodes per side whenever the subgraph has them.
        n_ep = max(self.cfg.n_intra, self.cfg.n_inter)
        self.key_nodes, ranked = [], []
        for p in self.parts:
            sub = data.sub_adj(p)
            self.key_nodes.append(p[select_key_nodes(sub, self.cfg.pagerank_alpha, self.cfg.key_ratio)])
            ranked.append(p[select_key_nodes(sub, self.cfg.pagerank_alpha, self.cfg.key_ratio, min_k=n_ep)])
        specs = build_virtual_edge_specs(self.parts, ranked, self.cfg.n_intra, self.cfg.n_inter,
                                         self.cfg.receivers, key_sets=self.key_nodes)
        torch.manual_seed(derive_seed(self.cfg.seed, "ve_init"))
        self.ve = VirtualEdgeLayer(specs, self.node_order, self.horizon, self.cfg.edge_dim, self.cfg.beta)

    # ------------------------------------------------------------------ helpers
    @property
    def node_order(self) -> np.ndarray:
        return np.concatenate(self.parts) if self.parts else np.zeros(0, dtype=np.int64)

    @property
    def offsets(self) -> List[Tuple[int, int]]:
        out, s = [], 0
        for p in self.parts:
            out.append((s, s + len(p)))
            s += len(p)
        return out

    def edge_index(self, k: int) -> torch.Tensor:
        return self._edge_index[k]

    def set_encoders_trainable(self, flag: bool) -> None:
        for enc in self.encoders:
            for p in enc.parameters():
                p.requires_grad_(flag)

    # ------------------------------------------------------------------ forward
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """H = [H_1; ...; H_M], with H_i = f_{theta_i}(X_i, E_i)  (Eq. 6)."""
        hs = [enc(x[:, :, a:b], self._edge_index[k])
              for k, (enc, (a, b)) in enumerate(zip(self.encoders, self.offsets))]
        return torch.cat(hs, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ve(self.encode(x))                                     # Eq. (11)

    # ------------------------------------------------------------------ unlearning bookkeeping
    def drop_nodes(self, forget: Sequence[int], data: STData) -> List[int]:
        """Remove U_N from the partition; re-initialise every affected encoder.

        Returns the stable ids of the affected subgraphs (Eq. 14). Must be called
        after `data.remove_nodes(forget)` so that edge indices exclude U_E.
        """
        forget = np.asarray(sorted(set(int(v) for v in forget)), dtype=np.int64)
        affected = [pid for pid, p in zip(self.part_ids, self.parts) if np.intersect1d(p, forget).size]
        new_parts, new_ids, new_encs, new_ei = [], [], nn.ModuleList(), []
        for pid, p, enc in zip(self.part_ids, self.parts, self.encoders):
            if pid in affected:
                p = np.setdiff1d(p, forget)
                if p.size == 0:            # the whole subgraph was deleted
                    continue
                enc = self._new_encoder(pid)
            new_parts.append(p)
            new_ids.append(pid)
            new_encs.append(enc)
            new_ei.append(data.edge_index(p))
        self.parts, self.part_ids, self.encoders, self._edge_index = new_parts, new_ids, new_encs, new_ei
        return affected
