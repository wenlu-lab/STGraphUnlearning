"""Spatial-entropy-guided partitioning (Section 3.2.1, Eq. 5).

Pipeline (Algorithm 1, lines 3 and 4):
  1. Spectral clustering on the unnormalized Laplacian L = D - A with the
     balance constraint |V_i| ~ N / M  ->  initial partition P^(0).
  2. Compute the normalized partition entropy bar{H}_P on a grid over the node
     coordinates. Accept if bar{H}_P >= 1 - eps.
  3. Otherwise run balanced redistribution: repeatedly take the subgraph with
     the lowest spatial entropy, move its node farthest (Euclidean) from the
     subgraph centroid to the highest-entropy subgraph j with
     |V_j| < N/M + delta, and recompute bar{H}_P. Stop when accepted or after
     `max_rebalance_iters` iterations (3 in the paper).
  4. On failure fall back to a size-balanced random partition (paper default).

For graphs without coordinates, 2-D topological coordinates are derived with a
Fruchterman-Reingold force-directed layout on the adjacency matrix.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .entropy import EntropyReport, evaluate_partition, grid_regions

log = logging.getLogger(__name__)


def force_directed_coords(adj: np.ndarray, seed: int = 0) -> np.ndarray:
    """Fruchterman-Reingold layout (networkx.spring_layout) -> (N, 2) coordinates."""
    import networkx as nx

    g = nx.from_numpy_array((np.asarray(adj) != 0).astype(np.int8))
    pos = nx.spring_layout(g, seed=seed)
    return np.array([pos[i] for i in range(adj.shape[0])], dtype=np.float64)


def balanced_sizes(n: int, m: int) -> np.ndarray:
    base, rem = divmod(n, m)
    return np.array([base + (1 if i < rem else 0) for i in range(m)], dtype=np.int64)


def _laplacian_embedding(adj: np.ndarray, m: int) -> np.ndarray:
    a = (np.asarray(adj, dtype=np.float64) != 0).astype(np.float64)
    a = np.maximum(a, a.T)
    np.fill_diagonal(a, 0.0)
    lap = np.diag(a.sum(1)) - a                       # L = D - A
    n = a.shape[0]
    if n <= 5000:
        _, vecs = np.linalg.eigh(lap)
        return vecs[:, :m]
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import eigsh

    _, vecs = eigsh(csr_matrix(lap), k=m, sigma=-1e-3, which="LM")
    return vecs


def _balanced_assign(emb: np.ndarray, m: int, seed: int) -> np.ndarray:
    """k-means centroids in the spectral embedding + capacity-constrained assignment."""
    from sklearn.cluster import KMeans

    n = emb.shape[0]
    km = KMeans(n_clusters=m, n_init=10, random_state=seed).fit(emb)
    dist = cdist(emb, km.cluster_centers_)                     # (N, M)
    sizes = balanced_sizes(n, m)
    labels = np.empty(n, dtype=np.int64)
    if n <= 4000:
        slot_owner = np.repeat(np.arange(m), sizes)
        rows, cols = linear_sum_assignment(np.repeat(dist, sizes, axis=1))
        labels[rows] = slot_owner[cols]
    else:  # greedy capacity assignment for very large graphs
        cap = sizes.copy()
        labels[:] = -1
        for flat in np.argsort(dist, axis=None, kind="stable"):
            v, c = divmod(int(flat), m)
            if labels[v] < 0 and cap[c] > 0:
                labels[v] = c
                cap[c] -= 1
    return labels


def spectral_balanced_partition(adj: np.ndarray, m: int, seed: int = 0) -> np.ndarray:
    """Initial partition P^(0): spectral clustering on L = D - A with |V_i| ~ N/M."""
    return _balanced_assign(_laplacian_embedding(adj, m), m, seed)


def random_balanced_partition(n: int, m: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    labels = np.empty(n, dtype=np.int64)
    start = 0
    for i, s in enumerate(balanced_sizes(n, m)):
        labels[perm[start:start + s]] = i
        start += s
    return labels


def labels_to_parts(labels: np.ndarray, m: int) -> List[np.ndarray]:
    return [np.sort(np.flatnonzero(labels == i)) for i in range(m)]


@dataclass
class Partition:
    """A partition P = {V_1, ..., V_M} over global node ids."""

    parts: List[np.ndarray]
    method: str
    report: EntropyReport
    history: List[dict] = field(default_factory=list)

    @property
    def num_parts(self) -> int:
        return len(self.parts)

    def labels(self, n: int) -> np.ndarray:
        lab = np.full(n, -1, dtype=np.int64)
        for i, p in enumerate(self.parts):
            lab[p] = i
        return lab

    def summary(self) -> dict:
        return {
            "method": self.method,
            "sizes": [int(len(p)) for p in self.parts],
            **self.report.as_dict(),
            "history": self.history,
        }


def _rebalance_step(labels, coords, region, num_regions, m, upper, lower, reports) -> bool:
    """One redistribution step. Returns False if no legal move exists."""
    h = np.array(reports.subgraph_entropy)
    sizes = np.bincount(labels, minlength=m)
    i_star = int(np.argmin(h))
    if sizes[i_star] - 1 < lower:
        return False
    members = np.flatnonzero(labels == i_star)
    centroid = coords[members].mean(axis=0)
    far = members[int(np.argmax(np.linalg.norm(coords[members] - centroid, axis=1)))]
    candidates = [j for j in range(m) if j != i_star and sizes[j] < upper]
    if not candidates:
        return False
    j_star = max(candidates, key=lambda j: h[j])
    labels[far] = j_star
    return True


def entropy_guided_partition(
    adj: np.ndarray,
    num_parts: int,
    coords: Optional[np.ndarray] = None,
    eps: float = 0.1,
    tau: float = 0.01,
    grid_size: Sequence[int] = (10, 10),
    delta: Optional[float] = None,
    max_rebalance_iters: int = 3,
    fallback: str = "random",
    seed: int = 0,
) -> Partition:
    """Solve Eq. (5) approximately: min edge cut s.t. size balance and bar{H}_P >= 1 - eps.

    Args:
        adj: (N, N) adjacency (non-zero = edge).
        num_parts: M.
        coords: (N, 2) node coordinates; derived by force-directed layout if None.
        eps: normalized entropy tolerance (paper: 0.1).
        tau: entropy-variance tolerance for "spatially adequate" (paper: 0.01).
        grid_size: spatial discretization, R = gx * gy (paper: 10 x 10).
        delta: size tolerance; default max(1, ceil(0.1 * N / M)).
        max_rebalance_iters: redistribution iterations before fallback (paper: 3).
        fallback: "random" (paper) or "best" (keep the best partition seen).
    """
    adj = np.asarray(adj)
    n, m = adj.shape[0], int(num_parts)
    if m < 1 or m > n:
        raise ValueError("num_parts must be in [1, N]")
    if coords is None:
        coords = force_directed_coords(adj, seed=seed)
    coords = np.asarray(coords, dtype=np.float64)
    region = grid_regions(coords, grid_size)
    num_regions = int(grid_size[0] * grid_size[1])
    if delta is None:
        delta = max(1.0, math.ceil(0.1 * n / m))
    upper, lower = n / m + delta, n / m - delta

    def report_of(lab):
        return evaluate_partition(labels_to_parts(lab, m), region, num_regions, eps, tau, np.arange(n))

    labels = spectral_balanced_partition(adj, m, seed=seed)
    rep = report_of(labels)
    history = [{"step": "spectral", "normalized_entropy": rep.normalized_entropy}]
    best = (rep.normalized_entropy, labels.copy(), rep)
    if rep.accepted:
        log.info("Spectral partition accepted: normalized entropy %.4f", rep.normalized_entropy)
        return Partition(labels_to_parts(labels, m), "spectral", rep, history)

    for it in range(max_rebalance_iters):
        if not _rebalance_step(labels, coords, region, num_regions, m, upper, lower, rep):
            history.append({"step": f"rebalance_{it + 1}", "status": "no legal move"})
            break
        rep = report_of(labels)
        history.append({"step": f"rebalance_{it + 1}", "normalized_entropy": rep.normalized_entropy})
        if rep.normalized_entropy > best[0]:
            best = (rep.normalized_entropy, labels.copy(), rep)
        if rep.accepted:
            log.info("Rebalanced partition accepted after %d step(s)", it + 1)
            return Partition(labels_to_parts(labels, m), "spectral+rebalance", rep, history)

    if fallback == "best":
        log.warning("Entropy criterion not met; keeping best partition (%.4f)", best[0])
        return Partition(labels_to_parts(best[1], m), "spectral(best)", best[2], history)
    if fallback != "random":
        raise ValueError("fallback must be 'random' or 'best'")
    labels = random_balanced_partition(n, m, seed=seed)
    rep = report_of(labels)
    history.append({"step": "fallback_random", "normalized_entropy": rep.normalized_entropy})
    log.warning("Entropy criterion not met; falling back to size-balanced random partition")
    return Partition(labels_to_parts(labels, m), "random_fallback", rep, history)


def edge_cut(adj: np.ndarray, parts: Sequence[np.ndarray]) -> int:
    """Objective of Eq. (5): number of edges crossing subgraphs (each undirected edge once)."""
    a = (np.asarray(adj) != 0)
    a = np.triu(np.logical_or(a, a.T), 1)
    lab = np.full(a.shape[0], -1)
    for i, p in enumerate(parts):
        lab[p] = i
    u, v = np.nonzero(a)
    return int((lab[u] != lab[v]).sum())
