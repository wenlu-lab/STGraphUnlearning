"""Spatial entropy utilities (Section 3.2.1 of the paper).

Implements
    Eq. (2)  H_s(V')      = - sum_r p_r(V') log p_r(V')
    Eq. (3)  H_P          = min_i H_s(V_i)
    Eq. (4)  bar{H}_P     = H_P / H_s(V)
plus the entropy variance sigma^2_H, the "spatially adequate" test
(bar{H}_P >= 1 - eps  and  sigma^2_H <= tau), and the diagnostic bound of
Theorem 3.1 (post-unlearning entropy bound).

All logarithms are natural logarithms.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np


def grid_regions(coords: np.ndarray, grid_size: Sequence[int] = (10, 10)) -> np.ndarray:
    """Discretize the spatial domain into R = gx * gy non-overlapping grid cells.

    The bounding box is taken over *all* nodes of the original graph, so every
    subgraph is measured against the same R regions.

    Returns an int array of shape (N,) with the region id of each node.
    """
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must have shape (N, 2)")
    gx, gy = int(grid_size[0]), int(grid_size[1])
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    cell = np.floor((coords - lo) / span * np.array([gx, gy])).astype(np.int64)
    cell[:, 0] = np.clip(cell[:, 0], 0, gx - 1)
    cell[:, 1] = np.clip(cell[:, 1], 0, gy - 1)
    return cell[:, 0] * gy + cell[:, 1]


def spatial_entropy(node_subset: Sequence[int], region_of_node: np.ndarray, num_regions: int) -> float:
    """Eq. (2): spatial entropy of a node subset V' (0 log 0 := 0)."""
    node_subset = np.asarray(node_subset, dtype=np.int64)
    if node_subset.size == 0:
        return 0.0
    counts = np.bincount(region_of_node[node_subset], minlength=num_regions).astype(np.float64)
    p = counts[counts > 0] / node_subset.size
    return float(-(p * np.log(p)).sum())


@dataclass
class EntropyReport:
    """Partition quality summary used by the entropy verification step."""

    subgraph_entropy: List[float]
    graph_entropy: float            # H_s(V)
    partition_entropy: float        # H_P,      Eq. (3)
    normalized_entropy: float       # bar{H}_P, Eq. (4)
    entropy_variance: float         # sigma^2_H
    eps: float
    tau: float
    num_regions: int
    accepted: bool = field(init=False)
    spatially_adequate: bool = field(init=False)

    def __post_init__(self):
        self.accepted = self.normalized_entropy >= 1.0 - self.eps
        self.spatially_adequate = self.accepted and self.entropy_variance <= self.tau

    def as_dict(self) -> dict:
        return {
            "subgraph_entropy": [round(h, 6) for h in self.subgraph_entropy],
            "graph_entropy": self.graph_entropy,
            "partition_entropy": self.partition_entropy,
            "normalized_entropy": self.normalized_entropy,
            "entropy_variance": self.entropy_variance,
            "eps": self.eps,
            "tau": self.tau,
            "num_regions": self.num_regions,
            "accepted": self.accepted,
            "spatially_adequate": self.spatially_adequate,
        }


def evaluate_partition(
    parts: Sequence[Sequence[int]],
    region_of_node: np.ndarray,
    num_regions: int,
    eps: float = 0.1,
    tau: float = 0.01,
    all_nodes: Sequence[int] | None = None,
) -> EntropyReport:
    """Compute H_s(V_i), H_P (Eq. 3), bar{H}_P (Eq. 4) and sigma^2_H for a partition."""
    if all_nodes is None:
        all_nodes = np.concatenate([np.asarray(p, dtype=np.int64) for p in parts])
    h_sub = [spatial_entropy(p, region_of_node, num_regions) for p in parts]
    h_all = spatial_entropy(all_nodes, region_of_node, num_regions)
    h_p = min(h_sub)
    # If the whole graph sits in one region, every partition is trivially non-degenerate.
    h_norm = 1.0 if h_all <= 0 else h_p / h_all
    h_mean = float(np.mean(h_sub))
    var = float(np.mean([(h - h_mean) ** 2 for h in h_sub]))
    return EntropyReport(h_sub, h_all, h_p, h_norm, var, eps, tau, num_regions)


def post_unlearning_entropy_bound(h_subgraph: float, gamma: float, num_regions: int) -> float:
    """Theorem 3.1: H_s(V_i \\ U_N) >= H_s(V_i) - gamma_i log R (diagnostic lower bound)."""
    return h_subgraph - gamma * np.log(num_regions)
