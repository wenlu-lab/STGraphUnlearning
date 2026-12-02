"""Two-stage training (Section 3.3) and the efficient unlearning protocol (Section 3.4).

Stage 1  (Eq. 12): each encoder f_{theta_i} is trained alone, with its own Adam
                   optimizer over a disjoint parameter group, on its own data
                   (X_i, E_i, y_i). This is what enforces gradient isolation (Eq. 7).
Stage 2  (Eq. 13): encoders are frozen; only the virtual edges are trained on a
                   full-graph L1 loss plus lambda * ||W_ve||^2.
Unlearn  (Eqs. 14 to 16): find S_affected, drop virtual edges incident to U_N,
                   retrain each affected encoder from a fresh initialisation on
                   V_i \\ U_N, then re-initialise and retrain the virtual edges with
                   frozen encoders. Encoders are unfrozen at the end.
"""
from __future__ import annotations

import copy
import logging
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from .data import STData
from .encoders import STEncoder
from .entropy import grid_regions, post_unlearning_entropy_bound, spatial_entropy
from .metrics import regression_metrics
from .model import IsleNet, IsleNetConfig, derive_seed

log = logging.getLogger(__name__)


def l1_loss(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """(1/B) sum_b sum_v ||y_{b,v} - yhat_{b,v}||_1   (Eqs. 12 and 13)."""
    return (pred - y).abs().sum() / pred.shape[0]


def _fit(module: nn.Module, params: Iterable[nn.Parameter], lr: float,
         train_batches: Callable[[], Iterable], val_batches: Callable[[], Iterable],
         loss_fn: Callable, val_loss_fn: Callable, max_epochs: int, patience: int,
         train_mode: Callable[[bool], None]) -> dict:
    """Adam + early stopping on validation loss; restores the best state."""
    opt = torch.optim.Adam(params, lr=lr)
    best, best_state, wait, epochs = float("inf"), copy.deepcopy(module.state_dict()), 0, 0
    for epoch in range(max_epochs):
        epochs = epoch + 1
        train_mode(True)
        for batch in train_batches():
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(batch)
            loss.backward()
            opt.step()
        train_mode(False)
        with torch.no_grad():
            vals = [(val_loss_fn(b).item(), b[0].shape[0]) for b in val_batches()]
        val = sum(v * n for v, n in vals) / max(1, sum(n for _, n in vals))
        if val < best - 1e-9:
            best, best_state, wait = val, copy.deepcopy(module.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    module.load_state_dict(best_state)
    return {"best_val_loss": best, "epochs": epochs}


# ---------------------------------------------------------------------------- stage 1
def train_encoder(model: IsleNet, k: int, data: STData, cfg: IsleNetConfig) -> dict:
    """Train encoder k in isolation on (X_k, E_k, y_k) with its own optimizer (Eqs. 7 and 12)."""
    enc, nodes, ei, pid = model.encoders[k], model.parts[k], model.edge_index(k), model.part_ids[k]
    seed = derive_seed(cfg.seed, "encoder_train", pid)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    for p in enc.parameters():
        p.requires_grad_(True)
    t0 = time.perf_counter()
    stats = _fit(
        enc, enc.parameters(), cfg.lr_stage1,
        train_batches=lambda: data.batches("train", nodes, cfg.batch_size, shuffle=True, generator=gen),
        val_batches=lambda: data.batches("val", nodes, cfg.batch_size),
        loss_fn=lambda b: l1_loss(enc(b[0], ei), b[1]),
        val_loss_fn=lambda b: l1_loss(enc(b[0], ei), b[1]),
        max_epochs=cfg.max_epochs_stage1, patience=cfg.patience, train_mode=enc.train)
    stats["seconds"] = time.perf_counter() - t0
    stats["subgraph"] = pid
    stats["num_nodes"] = int(len(nodes))
    return stats


def train_stage1(model: IsleNet, data: STData, cfg: IsleNetConfig,
                 which: Optional[Sequence[int]] = None) -> List[dict]:
    ks = range(len(model.encoders)) if which is None else [model.part_ids.index(pid) for pid in which]
    out = []
    for k in ks:
        out.append(train_encoder(model, k, data, cfg))
        log.info("stage 1 | subgraph %d (%d nodes): val L1 %.4f, %d epochs, %.1fs",
                 out[-1]["subgraph"], out[-1]["num_nodes"], out[-1]["best_val_loss"],
                 out[-1]["epochs"], out[-1]["seconds"])
    return out


# ---------------------------------------------------------------------------- stage 2
def train_stage2(model: IsleNet, data: STData, cfg: IsleNetConfig) -> dict:
    """Freeze encoders; train only the virtual edges (Eq. 13)."""
    model.set_encoders_trainable(False)
    for enc in model.encoders:
        enc.eval()
    nodes = model.node_order
    seed = derive_seed(cfg.seed, "ve_train")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    def encode(x):
        with torch.no_grad():
            return model.encode(x)

    t0 = time.perf_counter()
    stats = _fit(
        model.ve, model.ve.parameters(), cfg.lr_stage2,
        train_batches=lambda: data.batches("train", nodes, cfg.batch_size, shuffle=True, generator=gen),
        val_batches=lambda: data.batches("val", nodes, cfg.batch_size),
        loss_fn=lambda b: l1_loss(model.ve(encode(b[0])), b[1]) + cfg.ve_l2 * model.ve.l2_penalty(),
        val_loss_fn=lambda b: l1_loss(model.ve(encode(b[0])), b[1]),
        max_epochs=cfg.max_epochs_stage2, patience=cfg.patience, train_mode=model.ve.train)
    stats["seconds"] = time.perf_counter() - t0
    stats["num_virtual_edges"] = len(model.ve.specs)
    log.info("stage 2 | %d virtual edges: val L1 %.4f, %d epochs, %.1fs", stats["num_virtual_edges"],
             stats["best_val_loss"], stats["epochs"], stats["seconds"])
    return stats


def fit(model: IsleNet, data: STData, cfg: IsleNetConfig) -> dict:
    """Algorithm 1, training part."""
    t0 = time.perf_counter()
    s1 = train_stage1(model, data, cfg)
    s2 = train_stage2(model, data, cfg)
    return {"stage1": s1, "stage2": s2, "train_seconds": time.perf_counter() - t0}


# ---------------------------------------------------------------------------- unlearning
def unlearn(model: IsleNet, forget_nodes: Sequence[int], data: STData, cfg: IsleNetConfig) -> dict:
    """Algorithm 1, unlearning part. Mutates `model` and `data` in place."""
    t0 = time.perf_counter()
    forget = np.asarray(sorted(set(int(v) for v in forget_nodes) & set(model.node_order.tolist())), dtype=np.int64)
    fset = set(forget.tolist())

    # Eq. (15): virtual edges whose key nodes touch U_N are dropped
    kept = [s for s in model.ve.specs if not (set(s.endpoints.tolist()) & fset)]
    dropped = len(model.ve.specs) - len(kept)

    # Theorem 3.1 diagnostic: entropy of each affected subgraph before / after deletion
    entropy_diag = []
    if data.coords is not None:
        region = grid_regions(data.coords, cfg.grid_size)
        r = int(cfg.grid_size[0] * cfg.grid_size[1])
        for pid, p in zip(model.part_ids, model.parts):
            removed = np.intersect1d(p, forget)
            if removed.size:
                h_before = spatial_entropy(p, region, r)
                gamma = removed.size / p.size
                entropy_diag.append({
                    "subgraph": pid, "gamma": gamma, "H_before": h_before,
                    "H_after": spatial_entropy(np.setdiff1d(p, forget), region, r),
                    "theorem_bound": post_unlearning_entropy_bound(h_before, gamma, r)})

    data.remove_nodes(forget)                                    # X', A', U_E removed
    affected = model.drop_nodes(forget, data)                    # Eq. (14) + re-init
    t_retrain = time.perf_counter()
    s1 = train_stage1(model, data, cfg, which=[pid for pid in affected if pid in model.part_ids])  # Eq. (16)
    model.rebuild_virtual_edges(data)                            # recompute K_i, re-init B
    s2 = train_stage2(model, data, cfg)                          # Eq. (13) with frozen encoders
    model.set_encoders_trainable(True)                           # unfreeze for future fine-tuning
    total = time.perf_counter() - t0
    return {
        "num_forget_nodes": int(forget.size),
        "affected_subgraphs": affected,
        "virtual_edges_dropped_eq15": dropped,
        "virtual_edges_after_rebuild": len(model.ve.specs),
        "stage1": s1, "stage2": s2,
        "retrain_seconds": time.perf_counter() - t_retrain,
        "unlearn_seconds": total,
        "entropy_diagnostics": entropy_diag,
    }


# ---------------------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(fn: Callable[[torch.Tensor], torch.Tensor], data: STData, nodes: np.ndarray, split: str,
            batch_size: int = 64) -> Dict[str, np.ndarray]:
    preds, trues, lasts = [], [], []
    for x, y in data.batches(split, nodes, batch_size):
        p = fn(x)
        preds.append(data.inverse_target(p, nodes))
        trues.append(data.inverse_target(y, nodes))
        last = data.last_input_target(x).unsqueeze(-1)
        lasts.append(data.inverse_target(last, nodes).squeeze(-1))
    return {"pred": torch.cat(preds).numpy(), "true": torch.cat(trues).numpy(), "last": torch.cat(lasts).numpy()}


def evaluate(model: IsleNet, data: STData, split: str = "test") -> dict:
    model.eval()
    out = predict(model, data, model.node_order, split)
    return regression_metrics(out["pred"], out["true"], out["last"])


# ---------------------------------------------------------------------------- Scratch baseline
class FullGraphModel(nn.Module):
    """Monolithic ST-GNN trained on the whole (remaining) graph: the Scratch baseline."""

    def __init__(self, cfg: IsleNetConfig, data: STData):
        super().__init__()
        torch.manual_seed(derive_seed(cfg.seed, "scratch_init"))
        self.nodes = data.active_nodes
        self.encoder = STEncoder(data.F, data.horizon, cfg.backbone, cfg.hidden_dim, cfg.heads, cfg.dropout)
        self.register_buffer("ei", data.edge_index(self.nodes))

    def forward(self, x):
        return self.encoder(x, self.ei)


def train_scratch(data: STData, cfg: IsleNetConfig) -> tuple:
    model = FullGraphModel(cfg, data)
    seed = derive_seed(cfg.seed, "scratch_train")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    stats = _fit(
        model, model.parameters(), cfg.lr_stage1,
        train_batches=lambda: data.batches("train", model.nodes, cfg.batch_size, shuffle=True, generator=gen),
        val_batches=lambda: data.batches("val", model.nodes, cfg.batch_size),
        loss_fn=lambda b: l1_loss(model(b[0]), b[1]), val_loss_fn=lambda b: l1_loss(model(b[0]), b[1]),
        max_epochs=cfg.max_epochs_stage1, patience=cfg.patience, train_mode=model.train)
    stats["seconds"] = time.perf_counter() - t0
    model.eval()
    out = predict(model, data, model.nodes, "test")
    stats["test"] = regression_metrics(out["pred"], out["true"], out["last"])
    return model, stats
