import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from islenet import (IsleNet, IsleNetConfig, evaluate_partition, fit, grid_regions, make_synthetic,  # noqa: E402
                     pagerank, select_key_nodes, spatial_entropy, unlearn)
from islenet.encoders import STEncoder  # noqa: E402
from islenet.partition import entropy_guided_partition  # noqa: E402


def tiny_cfg(**kw):
    base = dict(num_parts=3, hidden_dim=8, edge_dim=8, max_epochs_stage1=2, max_epochs_stage2=2,
                patience=2, batch_size=16, seed=7)
    base.update(kw)
    return IsleNetConfig(**base)


def tiny_data():
    return make_synthetic(num_nodes=24, num_steps=200, seed=1, input_len=6, horizon=3)


# ----------------------------------------------------------------------------- Eq. (2) to (4)
def test_spatial_entropy_matches_definition():
    region = np.array([0, 0, 1, 2, 2, 2])
    h = spatial_entropy(np.arange(6), region, 4)
    p = np.array([2, 1, 3]) / 6
    assert math.isclose(h, -(p * np.log(p)).sum())
    assert spatial_entropy([0, 1], region, 4) == 0.0          # single region, 0 log 0 = 0
    assert spatial_entropy([], region, 4) == 0.0


def test_max_entropy_is_log_r():
    coords = np.array([[x + 0.5, y + 0.5] for x in range(4) for y in range(4)], dtype=float)
    region = grid_regions(coords, (4, 4))
    assert math.isclose(spatial_entropy(np.arange(16), region, 16), math.log(16))


def test_partition_entropy_and_normalization():
    region = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    rep = evaluate_partition([np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])[:2]], region, 4, eps=0.1,
                             all_nodes=np.arange(8))
    assert math.isclose(rep.partition_entropy, math.log(2))                # min_i H_s(V_i)
    assert math.isclose(rep.normalized_entropy, math.log(2) / math.log(4))  # / H_s(V)
    assert not rep.accepted


# ----------------------------------------------------------------------------- partitioning
@pytest.mark.parametrize("fallback", ["best", "random"])
def test_partition_is_disjoint_cover_and_balanced(fallback):
    data = tiny_data()
    p = entropy_guided_partition(data.adj, 3, coords=data.coords, fallback=fallback)
    allv = np.concatenate(p.parts)
    assert len(allv) == len(set(allv.tolist())) == data.N
    assert max(abs(len(v) - data.N / 3) for v in p.parts) <= max(1, math.ceil(0.1 * data.N / 3))


# ----------------------------------------------------------------------------- Eq. (8)
def test_pagerank_and_key_nodes():
    star = np.zeros((5, 5))
    star[0, 1:] = star[1:, 0] = 1
    pr = pagerank(star)
    assert math.isclose(pr.sum(), 1.0) and pr.argmax() == 0
    keys = select_key_nodes(np.ones((30, 30)) - np.eye(30))
    assert len(keys) == max(2, math.ceil(0.1 * 30))


# ----------------------------------------------------------------------------- Eqs. (9) to (11)
def test_virtual_edge_count_and_shapes():
    data = tiny_data()
    cfg = tiny_cfg(num_parts=4)
    model = IsleNet.from_data(cfg, data)
    m = 4
    assert len(model.ve.specs) == m + m * (m - 1) // 2
    assert all(len(s.endpoints) == 2 for s in model.ve.specs if s.kind == "intra")
    assert all(len(s.endpoints) == 6 for s in model.ve.specs if s.kind == "inter")
    x, _ = next(data.batches("train", model.node_order, 4))
    assert model(x).shape == (4, data.N, data.horizon)


# ----------------------------------------------------------------------------- Eq. (7)
def test_gradient_isolation():
    data = tiny_data()
    model = IsleNet.from_data(tiny_cfg(), data)
    x, y = next(data.batches("train", model.parts[0], 4))
    loss = (model.encoders[0](x, model.edge_index(0)) - y).abs().sum()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoders[0].parameters())
    for enc in list(model.encoders)[1:]:
        assert all(p.grad is None for p in enc.parameters())


# ----------------------------------------------------------------------------- exact unlearning
def _params(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def test_unlearning_is_exact_and_local():
    cfg = tiny_cfg()
    data = tiny_data()
    model = IsleNet.from_data(cfg, data)
    parts_before = [p.copy() for p in model.parts]
    fit(model, data, cfg)
    before = [_params(e) for e in model.encoders]

    forget = parts_before[0][:2]                     # only subgraph 0 is affected
    rep = unlearn(model, forget, data, cfg)
    assert rep["affected_subgraphs"] == [0]
    # untouched encoders keep their weights bit for bit
    for k in (1, 2):
        after = _params(model.encoders[k])
        assert all(torch.equal(before[k][n], after[n]) for n in after)
    # deleted nodes are gone from the model, its edges and every virtual edge
    assert not set(forget.tolist()) & set(model.node_order.tolist())
    for s in model.ve.specs:
        assert not set(forget.tolist()) & set(s.endpoints.tolist())
        assert not set(forget.tolist()) & set(s.receivers.tolist())

    # Exactness: identical to a model trained from scratch on G' with the same partition
    ref_data = tiny_data()
    ref_data.remove_nodes(forget)
    ref_parts = [np.setdiff1d(p, forget) for p in parts_before]
    ref = IsleNet(cfg, ref_data, ref_parts)
    fit(ref, ref_data, cfg)
    a, b = _params(model), _params(ref)
    assert a.keys() == b.keys()
    for n in a:
        assert torch.equal(a[n], b[n]), n

    # predictions on G' are finite: no deleted (NaN-poisoned) data was read
    model.eval()
    x, _ = next(data.batches("test", model.node_order, 8))
    assert torch.isfinite(model(x)).all()


@pytest.mark.parametrize("backbone", ["stgcn", "stgat", "stgatv2", "stsage"])
def test_backbones_forward(backbone):
    enc = STEncoder(in_dim=2, horizon=3, backbone=backbone, hidden_dim=8, heads=2)
    ei = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    out = enc(torch.randn(4, 5, 3, 2), ei)
    assert out.shape == (4, 3, 3)
    out.sum().backward()
