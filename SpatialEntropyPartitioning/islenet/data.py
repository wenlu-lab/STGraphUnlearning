"""Spatiotemporal data handling.

Dataset file format (.npz):
    data   : float array (T, N, F)   node time series
    adj    : array (N, N)            adjacency (non-zero = edge)
    coords : float array (N, 2)      optional node coordinates

Design choices that matter for exact unlearning:
  * Normalization is z-score *per node* (and per feature), fitted on the
    training split only. A shared scaler would mix the statistics of nodes
    that may later be deleted into every other node's inputs.
  * `remove_nodes` overwrites the deleted nodes' series and scaler entries
    with NaN. Anything that still reads them produces NaN, which turns any
    accidental leakage into a loud failure instead of a silent one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass
class SplitWindows:
    starts: np.ndarray        # window start indices into the time axis


class STData:
    """Holds the full (T, N, F) tensor, the graph, and the sliding-window splits."""

    def __init__(self, data: np.ndarray, adj: np.ndarray, coords: Optional[np.ndarray] = None,
                 input_len: int = 12, horizon: int = 12, target_feature: int = 0,
                 split: Tuple[float, float, float] = (0.7, 0.15, 0.15)):
        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 2:
            data = data[:, :, None]
        self.T, self.N, self.F = data.shape
        self.adj = (np.asarray(adj) != 0).astype(np.float32)
        self.adj = np.maximum(self.adj, self.adj.T)
        np.fill_diagonal(self.adj, 0.0)
        self.coords = None if coords is None else np.asarray(coords, dtype=np.float64)
        self.input_len, self.horizon, self.target = input_len, horizon, target_feature
        self.active = np.ones(self.N, dtype=bool)

        n_win = self.T - input_len - horizon + 1
        if n_win <= 0:
            raise ValueError("time series too short for input_len + horizon")
        t_train = int(self.T * split[0])
        t_val = int(self.T * (split[0] + split[1]))
        starts = np.arange(n_win)
        end = starts + input_len + horizon            # exclusive end of each window
        self.splits = {
            "train": SplitWindows(starts[end <= t_train]),
            "val": SplitWindows(starts[(starts >= t_train) & (end <= t_val)]),
            "test": SplitWindows(starts[starts >= t_val]),
        }
        train_part = data[:t_train]
        self.mean = train_part.mean(axis=0)                   # (N, F)
        self.std = train_part.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        self.values = torch.from_numpy((data - self.mean) / self.std)

    # ------------------------------------------------------------------ graph helpers
    def edge_index(self, nodes: Sequence[int]) -> torch.Tensor:
        """Local edge index of the subgraph induced by `nodes` (both directions)."""
        nodes = np.asarray(nodes, dtype=np.int64)
        sub = self.adj[np.ix_(nodes, nodes)]
        src, dst = np.nonzero(sub)
        return torch.as_tensor(np.stack([src, dst]), dtype=torch.long)

    def sub_adj(self, nodes: Sequence[int]) -> np.ndarray:
        nodes = np.asarray(nodes, dtype=np.int64)
        return self.adj[np.ix_(nodes, nodes)]

    @property
    def active_nodes(self) -> np.ndarray:
        return np.flatnonzero(self.active)

    # ------------------------------------------------------------------ batches
    def batches(self, split: str, nodes: Sequence[int], batch_size: int = 32, shuffle: bool = False,
                generator: Optional[torch.Generator] = None) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """Yield (x, y): x (B, T_in, n, F) and y (B, n, H) restricted to `nodes`."""
        nodes_t = torch.as_tensor(np.asarray(nodes, dtype=np.int64))
        starts = torch.as_tensor(self.splits[split].starts)
        if shuffle:
            starts = starts[torch.randperm(len(starts), generator=generator)]
        for k in range(0, len(starts), batch_size):
            s = starts[k:k + batch_size]
            idx_in = s[:, None] + torch.arange(self.input_len)
            idx_out = s[:, None] + self.input_len + torch.arange(self.horizon)
            x = self.values[idx_in][:, :, nodes_t]                          # (B, T_in, n, F)
            y = self.values[idx_out][:, :, nodes_t, self.target].transpose(1, 2)   # (B, n, H)
            yield x, y

    def inverse_target(self, y: torch.Tensor, nodes: Sequence[int]) -> torch.Tensor:
        """Undo the per-node scaling of the target feature. y: (..., n, H)."""
        nodes = np.asarray(nodes, dtype=np.int64)
        mu = torch.as_tensor(self.mean[nodes, self.target]).view(-1, 1)
        sd = torch.as_tensor(self.std[nodes, self.target]).view(-1, 1)
        return y * sd + mu

    def last_input_target(self, x: torch.Tensor) -> torch.Tensor:
        """Last observed (scaled) target value per node, (B, n)."""
        return x[:, -1, :, self.target]

    # ------------------------------------------------------------------ unlearning
    def remove_nodes(self, nodes: Sequence[int]) -> None:
        """Delete U_N: drop their edges, poison their data with NaN, mark them inactive."""
        nodes = np.asarray(nodes, dtype=np.int64)
        self.active[nodes] = False
        self.adj[nodes, :] = 0.0
        self.adj[:, nodes] = 0.0
        self.values[:, nodes] = float("nan")
        self.mean[nodes] = np.nan
        self.std[nodes] = np.nan

    # ------------------------------------------------------------------ io
    @classmethod
    def from_npz(cls, path: str, **kw) -> "STData":
        z = np.load(path, allow_pickle=False)
        return cls(z["data"], z["adj"], z["coords"] if "coords" in z.files else None, **kw)


def make_synthetic(num_nodes: int = 60, num_steps: int = 2000, seed: int = 0, radius: float | None = None,
                   **kw) -> STData:
    """Random geometric graph with diffusing periodic signals plus noise (for smoke tests)."""
    rng = np.random.default_rng(seed)
    coords = rng.random((num_nodes, 2))
    radius = radius or 1.8 / np.sqrt(num_nodes)
    d = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    adj = ((d < radius) & (d > 0)).astype(np.float32)
    deg = adj.sum(1, keepdims=True)
    mix = 0.6 * np.eye(num_nodes) + 0.4 * np.divide(adj, deg, out=np.zeros_like(adj), where=deg > 0)
    t = np.arange(num_steps)[:, None]
    period = rng.uniform(20, 60, size=num_nodes)
    phase = 2 * np.pi * coords[:, 0]
    base = np.sin(2 * np.pi * t / period + phase) + 0.5 * np.sin(2 * np.pi * t / 7.0)
    x = np.zeros((num_steps, num_nodes))
    for k in range(num_steps):
        prev = x[k - 1] if k else 0.0
        x[k] = 0.5 * (mix @ (prev if k else np.zeros(num_nodes))) + base[k] + 0.1 * rng.standard_normal(num_nodes)
    data = (10.0 + 3.0 * x)[:, :, None]
    return STData(data, adj, coords, **kw)
