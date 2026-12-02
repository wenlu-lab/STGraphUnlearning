# Spatio-Temporal Graph Unlearning

Code for our work on machine unlearning for spatio-temporal graph neural networks (ST-GNNs). Privacy regulations such as the GDPR and the CCPA require trained models to forget data on request. On a spatio-temporal graph this is hard, because every node's information spreads through both spatial and temporal message passing, so erasing one node normally costs as much as retraining the whole model.

This repository contains two projects, one per paper:

| Folder | Method | Paper | Venue |
|---|---|---|---|
| [`SpatialEntropyPartitioning/`](./SpatialEntropyPartitioning) | **IsleNet** | Spatial Entropy based Partitioning for Spatiotemporal Graph Unlearning | SIAM SDM 2026 · [paper](https://epubs.siam.org/doi/abs/10.1137/1.9781611979329.27) · [arXiv:2608.29360](https://arxiv.org/abs/2608.29360) |
| [`CallosumNet/`](./CallosumNet) | **CallosumNet** | Unlearning on Spatio-Temporal Graphs through Subgraph Virtual Edge Reconstruction | ACM SIGSPATIAL 2026 · [arXiv:2608.29369](https://arxiv.org/abs/2608.29369) |
| [`STEPS`](https://github.com/wenlu-lab/STEPS) | **STEPS** | **S**patio-**T**emporal graph complexity **E**valuation, determining the number of shards, establishing the **P**artition-Aggregation strategy, and defining the **S**ub-model scale | AAAI 2025 · [paper](https://ojs.aaai.org/index.php/AAAI/article/view/35259)|
## IsleNet (SIAM SDM 2026)

**Spatial Entropy based Partitioning for Spatiotemporal Graph Unlearning**
Qiming Guo, Wenbo Sun, Ye Wang, Wenlu Wang
*Proceedings of the 2026 SIAM International Conference on Data Mining (SDM26)*
[Paper](https://epubs.siam.org/doi/abs/10.1137/1.9781611979329.27) · [arXiv](https://arxiv.org/abs/2608.29360) · [PDF](https://arxiv.org/pdf/2608.29360) · Code: [`SpatialEntropyPartitioning/`](./SpatialEntropyPartitioning)

IsleNet uses spatial-entropy-guided partitioning to create balanced, locally coherent subgraphs, trains one encoder per subgraph in isolation, and reconnects the subgraphs with lightweight virtual edges. On an unlearning request only the affected subgraph encoder and the virtual-edge layer are retrained, which gives exact removal at low cost. On four real-world benchmarks IsleNet reaches up to 94% of full-graph accuracy while reducing unlearning time by up to an order of magnitude.

```bash
cd SpatialEntropyPartitioning
pip install -r requirements.txt
python main.py --synthetic --epochs 5 --scratch
```

See the [IsleNet README](./SpatialEntropyPartitioning/README.md) for usage and the mapping from the paper's equations to the code.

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

## CallosumNet (ACM SIGSPATIAL 2026)

**Unlearning on Spatio-Temporal Graphs through Subgraph Virtual Edge Reconstruction**
Qiming Guo, Wenbo Sun, Chen Pan, Ye Wang, Wenlu Wang
*The ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems 2026 (ACM SIGSPATIAL 2026)*
[arXiv](https://arxiv.org/abs/2608.29369) · [PDF](https://arxiv.org/pdf/2608.29369) · Code: [`CallosumNet/`](./CallosumNet)

CallosumNet is inspired by the corpus callosum, which lets the two brain hemispheres work independently while staying synchronized. It (1) reconstructs subgraphs using biologically inspired virtual edges and (2) restores the interlinked spatio-temporal dependencies among subgraphs through a lightweight meta-graph integration layer. On four real-world datasets CallosumNet achieves complete unlearning while keeping accuracy very close to the gold model.

```bash
cd CallosumNet
conda env create -f environment.yml && conda activate stunl
python callosumnet.py --datasets PeMS08 --model_type STGCN --experiment_mode subgraph_aggregation \
  --num_partitions 4 --hidden_features 128 --epochs 60 --agg_epochs 30 --unlearn_rate 0.10
```

See the [CallosumNet README](./CallosumNet/README.md) for setup, data (PeMS08 is included) and experiment commands.

```bibtex
@article{guo2026unlearning,
  title={Unlearning on Spatio-Temporal Graphs through Subgraph Virtual Edge Reconstruction},
  author={Guo, Qiming and Sun, Wenbo and Pan, Chen and Wang, Ye and Wang, Wenlu},
  journal={arXiv preprint arXiv:2608.29369},
  year={2026}
}
```

## STEPS (AAAI 2025)

**STEPS** (**S**patio-**T**emporal graph complexity **E**valuation, determining the number of shards, establishing the **P**artition-Aggregation strategy, and defining the **S**ub-model scale) is our earlier framework for spatio-temporal graph unlearning, published at [AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/35259). Code: [wenlu-lab/STEPS](https://github.com/wenlu-lab/STEPS).

## Acknowledgment

This work was partially supported by NSF Awards No. 2318641 and No. 2112631.
