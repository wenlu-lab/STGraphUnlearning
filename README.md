# Spatial-temporal Graph Unlearning

Code for our line of work on machine unlearning for spatiotemporal graph neural networks.

## STEPS

**STEPS** - **S**patio-**T**emporal graph complexity **E**valuation, determining the number of shards, establishing the **P**artition-Aggregation strategy, and defining the **S**ub-model scale.

[Link to repo](https://github.com/wenlu-lab/STEPS)

Published in [AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/35259)

## IsleNet: Spatial Entropy based Partitioning

Path: ```./SpatialEntropyPartitioning/```

Published in SIAM SDM 2026 ([arXiv:2608.29360](https://arxiv.org/abs/2608.29360))

IsleNet partitions the ST-graph into balanced, locally coherent subgraphs verified by spatial entropy, trains one encoder per subgraph in isolation, and reconnects the subgraphs with lightweight virtual edges. An unlearning request retrains only the affected subgraph encoder and the virtual-edge layer, giving exact and fast deletion. See the [IsleNet README](./SpatialEntropyPartitioning/README.md) for installation, usage, and the mapping from the paper's equations to the code.

```bash
cd SpatialEntropyPartitioning
pip install -r requirements.txt
python main.py --synthetic --epochs 5 --scratch
```

## CallosumNet

Path: ```./CallosumNet/```

Published in [ACM SIGSPATIAL 2026]()
