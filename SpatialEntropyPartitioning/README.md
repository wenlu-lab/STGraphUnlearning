# IsleNet: Spatial Entropy based Partitioning for Spatiotemporal Graph Unlearning

Official implementation of **IsleNet** (*Island Network for Unlearning Spatiotemporal Graphs*), published at **SIAM SDM 2026**.

> Qiming Guo, Wenbo Sun, Ye Wang, Wenlu Wang. *Spatial Entropy based Partitioning for Spatiotemporal Graph Unlearning.* Proceedings of the 2026 SIAM International Conference on Data Mining (SDM26), pp. 371–379. [Paper](https://epubs.siam.org/doi/abs/10.1137/1.9781611979329.27) · [arXiv:2608.29360](https://arxiv.org/abs/2608.29360) · [PDF](https://arxiv.org/pdf/2608.29360)

Privacy regulations such as the GDPR and the CCPA require removing a user's data from trained models. On a spatiotemporal graph this normally forces full retraining, because every node's information spreads through both spatial and temporal message passing. IsleNet makes unlearning both **exact** and **efficient**:

1. **Spatial-entropy-guided partitioning.** The graph is split by balanced spectral clustering into $M$ locally coherent subgraphs; spatial entropy verifies that no subgraph degenerates.
2. **Subgraph-independent encoders.** Each subgraph gets its own ST-GNN encoder and its own optimizer (gradient isolation).
3. **Virtual edges.** Lightweight, attention-based virtual edges between PageRank key nodes restore the cross-subgraph context lost by partitioning. They are trained in a second stage with all encoders frozen.
4. **Localized unlearning.** A deletion request retrains only the affected subgraph encoder(s) and rebuilds the virtual-edge layer; every other encoder keeps its weights.

## Installation

```bash
cd SpatialEntropyPartitioning
pip install -r requirements.txt
```

Pure PyTorch: the four backbones are implemented with edge-list message passing, so `torch_geometric` is not required. CPU and GPU both work.

## Quick start

```bash
# synthetic smoke test (about 2 minutes on CPU)
python main.py --synthetic --epochs 5 --scratch

# a real dataset, paper protocol: M = 4, 10% node unlearning, 5 seeds, Scratch baselines
python main.py --data data/PEMS08.npz --backbone stgcn --num_parts 4 \
    --unlearn_ratio 0.1 --seeds 0 1 2 3 4 --scratch --out results/pems08_stgcn.json
```

`main.py` partitions the graph, runs two-stage training, evaluates (0% unlearning), deletes a random `--unlearn_ratio` fraction of nodes, unlearns, and evaluates again. With `--scratch` it also trains the monolithic model on the full graph (Scratch-100%) and on the remaining graph (Scratch-90%), and reports the paper's Bounded Similarity and Ratio Score plus the unlearning speedup.

### Python API

```python
from islenet import IsleNet, IsleNetConfig, STData, fit, unlearn, evaluate

data = STData.from_npz("data/PEMS08.npz", input_len=12, horizon=12)
cfg = IsleNetConfig(num_parts=4, backbone="stgcn")

model = IsleNet.from_data(cfg, data)          # entropy-guided partition + model
print(model.partition.summary())              # sizes, H_s(V_i), normalized entropy, variance
fit(model, data, cfg)                         # stage 1 + stage 2
print(evaluate(model, data))                  # MAE, MSE, RMSE, R2, TrendF1

report = unlearn(model, forget_nodes=[3, 17, 42], data=data, cfg=cfg)
print(report["affected_subgraphs"], report["unlearn_seconds"])
```

## Data format

One `.npz` file per dataset:

| key | shape | description |
|---|---|---|
| `data` | `(T, N, F)` | node time series (feature `--target_feature` is forecast) |
| `adj` | `(N, N)` | adjacency matrix, non-zero means an edge (symmetrized) |
| `coords` | `(N, 2)` | optional node coordinates; if missing, Fruchterman–Reingold layout coordinates are derived from `adj` |

The series is split temporally 70% / 15% / 15% (train / val / test). Inputs are `input_len` steps (default 12) and targets are the next `horizon` steps (default 12). `tools/prepare_pems.py` converts PeMS data in the common ASTGCN layout (`PEMS08.npz` + `PEMS08.csv`).

Datasets used in the paper: RWW (23 nodes), PeMS08 (170 nodes), Global Weather (1,000 nodes), and Human Mobility Flow (3,220 nodes); see the paper for sources.

## From the paper to the code

| Paper | Formula | Code |
|---|---|---|
| Eq. (2) spatial entropy | $H_s(\mathcal{V}') = -\sum_{r=1}^{R} p_r(\mathcal{V}') \log p_r(\mathcal{V}')$ | `entropy.spatial_entropy` |
| Eq. (3) partitioning entropy | $H_{\mathcal{P}} = \min_i H_s(\mathcal{V}_i)$ | `entropy.evaluate_partition` |
| Eq. (4) normalized entropy | $\bar{H}_{\mathcal{P}} = H_{\mathcal{P}} / H_s(\mathcal{V})$, accept if $\bar{H}_{\mathcal{P}} \ge 1-\epsilon$ | `entropy.EntropyReport.accepted` |
| entropy variance | $\sigma^2_H = \frac{1}{M}\sum_i (H_s(\mathcal{V}_i) - \bar{H}_s)^2 \le \tau$ | `EntropyReport.spatially_adequate` |
| Eq. (5) partition objective | min edge cut s.t. $\lvert \lvert\mathcal{V}_i\rvert - N/M \rvert \le \delta$, $\bar{H}_{\mathcal{P}} \ge 1-\epsilon$ | `partition.entropy_guided_partition`, `partition.edge_cut` |
| spectral clustering | $\mathbf{L} = \mathbf{D} - \mathbf{A}$, balanced sizes | `partition.spectral_balanced_partition` |
| balanced redistribution | move farthest node of lowest-entropy subgraph | `partition._rebalance_step` |
| Theorem 3.1 bound | $H_s(\mathcal{V}_i \setminus \mathcal{U}_N) \ge H_s(\mathcal{V}_i) - \gamma_i \log R$ | `entropy.post_unlearning_entropy_bound` (logged in `unlearn` report) |
| Eq. (6) encoder | $\mathbf{H}_i = f_{\theta_i}(\mathbf{X}_i, \mathbf{E}_i)$ | `encoders.STEncoder` (GCN / GAT / GATv2 / SAGE + GRU) |
| Eq. (7) gradient isolation | $\partial \mathcal{L}_i / \partial \theta_j = 0,\ i \ne j$ | `trainer.train_encoder`: one Adam per encoder, data of $\mathcal{V}_i$ only |
| Eq. (8) key nodes | $\mathcal{K}_i = \mathrm{TopK}(\mathbf{p}, k_i)$, $k_i = \max(2, \lceil 0.1\lvert\mathcal{V}_i\rvert\rceil)$ | `virtual_edges.pagerank`, `select_key_nodes` |
| Eq. (9) attention | $\mathbf{W} = \mathrm{softmax}(\mathbf{H}_{\mathcal{K}}\mathbf{H}_{\mathcal{K}}^\top / D)$ | `virtual_edges.VirtualEdge.forward` |
| Eq. (10) edge feature | $\mathbf{h}_b = \mathrm{MLP}(\mathrm{flatten}(\mathbf{W}\mathbf{H}_{\mathcal{K}}))$ | `virtual_edges.VirtualEdge` |
| edge set | $M$ intra (top-2) + $\binom{M}{2}$ inter (top-3 + top-3) | `virtual_edges.build_virtual_edge_specs` |
| Eq. (11) residual aggregation | $\mathbf{H}^{\text{enh}} = \mathbf{H} + \beta \sum_b \mathbf{P}_b \mathrm{Proj}(\mathbf{h}_b)$ | `virtual_edges.VirtualEdgeLayer.forward` |
| Eq. (12) stage 1 loss | $\mathcal{L}_i = \frac{1}{B}\sum_b \sum_{v \in \mathcal{V}_i} \lVert \mathbf{y} - f_{\theta_i}(\cdot)_v \rVert_1$ | `trainer.l1_loss`, `trainer.train_stage1` |
| Eq. (13) stage 2 loss | full-graph $L_1$ + $\lambda \lVert \mathcal{W}_{\text{ve}} \rVert_2^2$, encoders frozen | `trainer.train_stage2`, `VirtualEdgeLayer.l2_penalty` |
| Eq. (14) affected subgraphs | $\mathcal{S}_{\text{affected}} = \{i : \mathcal{V}_i \cap \mathcal{U}_N \ne \emptyset\}$ | `model.IsleNet.drop_nodes` |
| Eq. (15) edge update | $\mathcal{B}^{\text{new}} = \{b : \mathcal{K}_b \cap \mathcal{U}_N = \emptyset\}$ | `trainer.unlearn` |
| Eq. (16) local retraining | $\theta_i^{\text{new}} = \arg\min_\theta \mathcal{L}_i(\theta, \mathbf{X}_i', \mathbf{E}_i', \mathbf{y}_i')$ | `trainer.unlearn` |
| Algorithm 1 | training + unlearning | `trainer.fit`, `trainer.unlearn` |

Default hyperparameters follow Section 4.1: $M=4$, $\epsilon=0.1$, $\tau=0.01$, $10\times10$ grid, PageRank $\alpha=0.85$, $\beta=0.1$, $\lambda=10^{-4}$, Adam with learning rate $10^{-3}$ (stage 1) and $5\times10^{-4}$ (stage 2), batch size 32, early stopping patience 10.

## Exactness

The paper calls unlearning exact when the unlearned model cannot be distinguished from a model retrained from scratch on $\mathcal{G}'$ under the same partition and protocol. The code enforces this mechanically:

* each encoder has its own optimizer and only ever sees the data of its own subgraph (Eq. 7);
* inputs are normalized **per node**, so no deleted node's statistics enter another node's inputs;
* each component is initialized and shuffled from a seed derived from its subgraph id, so retraining reproduces exactly what training from scratch on $\mathcal{G}'$ would produce;
* the virtual-edge layer is re-initialized and retrained after every deletion;
* deleted nodes' data are overwritten with `NaN`, so any accidental read shows up as `NaN` output.

`tests/test_islenet.py::test_unlearning_is_exact_and_local` checks that, after unlearning, every parameter of the model is **bitwise identical** to a model trained from scratch on $\mathcal{G}'$, and that untouched encoders are unchanged.

```bash
python -m pytest -q tests
```

## Implementation notes

The following details are not fully pinned down in the paper. The defaults below are documented choices, and each can be changed by a flag.

* **Entropy fallback (`--fallback`).** With compact spectral clusters on a fixed $R$-cell grid, each of $M$ subgraphs covers roughly $1/M$ of the occupied cells, so $\bar{H}_{\mathcal{P}} \approx \log(R^+/M)/\log R^+$, about 0.70 for $M=4$ and $R=100$, below the $1-\epsilon = 0.9$ threshold. The default `best` therefore keeps the best spectral partition, and the paper's size-balanced random fallback is available with `--fallback random`. The partition report (normalized entropy, variance, history of redistribution steps) is written to the results JSON in either case.
* **Endpoints of inter-subgraph edges.** Eq. (8) gives $k_i = 2$ for subgraphs with 20 nodes or fewer, while inter-subgraph edges use the top-3 nodes of each side. Endpoints are therefore taken from the same PageRank ranking extended to at least 3 nodes; $\mathcal{K}_i$ itself follows Eq. (8).
* **Receivers $\mathbf{P}_b$ (`--receivers`).** By default a virtual edge broadcasts to all nodes of the subgraph(s) it connects (`subgraph`). The alternatives `keynodes` ($\mathcal{K}_i$ of the connected subgraphs) and `endpoints` (only the edge's own key nodes) are available.
* **Encoder output.** Encoders output the $H$-step forecast directly, so $D$ in Eqs. (9) to (11) equals the horizon, and the stage 1 loss (Eq. 12) applies to the encoder output.
* **Hidden size.** Set with `--hidden_dim` (default 64).

## Repository layout

```
SpatialEntropyPartitioning/
├── islenet/
│   ├── entropy.py        # Eqs. (2) to (4), variance, Theorem 3.1 bound
│   ├── partition.py      # Eq. (5): spectral clustering, redistribution, fallback
│   ├── encoders.py       # Eq. (6): ST-GCN / ST-GAT / ST-GATv2 / ST-SAGE
│   ├── virtual_edges.py  # Eqs. (8) to (11)
│   ├── model.py          # IsleNet module and config
│   ├── trainer.py        # Eqs. (12) to (16), Algorithm 1, Scratch baseline
│   ├── data.py           # data loading, per-node scaling, node removal
│   └── metrics.py        # MAE, MSE, RMSE, R2, Trend F1, similarity scores
├── tools/prepare_pems.py
├── tests/test_islenet.py
├── main.py
└── requirements.txt
```

## Citation

```bibtex
@inproceedings{guo2026spatial,
  title={Spatial Entropy based Partitioning for Spatiotemporal Graph Unlearning},
  author={Guo, Qiming and Sun, Wenbo and Wang, Ye and Wang, Wenlu},
  booktitle={Proceedings of the 2026 SIAM International Conference on Data Mining (SDM)},
  pages={371--379},
  year={2026},
  organization={SIAM}
}
```

## Acknowledgment

This work was partially supported by NSF Awards No. 2318641 and No. 2112631.
