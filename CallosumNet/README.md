# CallosumNet

Code for **"Unlearning on Spatio-Temporal Graphs through Subgraph Virtual Edge Reconstruction"**, ACM SIGSPATIAL 2026.

> Qiming Guo, Wenbo Sun, Chen Pan, Ye Wang, Wenlu Wang. In *The 34th ACM International Conference on Advances in Geographic Information Systems (SIGSPATIAL '26)*, Riverside, CA, USA. [DOI: 10.1145/3841645.3843433](https://doi.org/10.1145/3841645.3843433) · [arXiv:2608.29369](https://arxiv.org/abs/2608.29369)

CallosumNet is a divide-and-conquer framework for spatio-temporal graph unlearning, inspired by the corpus callosum that connects the two brain hemispheres:

1. **Enhanced Subgraph Construction (ESC)** splits the graph along a correlation-driven backbone path into $M$ subgraphs and adds virtual edges (isolated-node repair and a K-Ring over boundary nodes) so each subgraph stays well connected.
2. **Global Ganglion Bridging (GGB)** trains one ST-GNN per subgraph, freezes them, and restores global context through ganglion nodes (MLPs over PageRank key nodes) and a Transformer-based aggregator on a meta-graph.
3. **Unlearning on demand** removes the requested nodes from their host subgraphs and rebuilds the virtual edges and the meta-graph.

Supported backbones: STGCN, ST-GAT, ST-GATv2, ST-SAGE.

## Requirements

An NVIDIA GPU with CUDA is required (the script uses CUDA timing, bf16 autocast and `torch.compile`). Tested with Python 3.10, PyTorch 2.4.0 (CUDA 12.1) and PyTorch Geometric 2.3.1.

```bash
# option 1: the exact conda environment
conda env create -f environment.yml
conda activate stunl

# option 2: pip
conda create -n callo python=3.10 -y && conda activate callo
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Data

Each dataset lives in `data/<name>/` with two files:

| file | content |
|---|---|
| `adj.csv` | $N \times N$ adjacency matrix with an index column (non-zero means an edge) |
| `flow.xlsx` | $T \times N$ time series, one column per node |

**PeMS08** (170 sensors, 17,856 five-minute steps) is included in `data/PeMS08/`. Other datasets used in the paper (RWW, Global Weather, Human Mobility Flow) go into the same layout; the dataset names the loader accepts are listed in `dataset_paths` inside `load_data()` in `callosumnet.py`.

Each node is min-max scaled, input windows are 12 steps, the forecast horizon is 12 steps, and the windows are split 70% / 15% / 15% in time.

## Running

All experiments are run with `callosumnet.py`. Results go to `results/<timestamp>/`, and every run appends a row to `results/runs_summary.csv`.

**Full CallosumNet (ESC + GGB), 10% node unlearning**

```bash
python callosumnet.py \
  --datasets PeMS08 --model_type STGCN \
  --experiment_mode subgraph_aggregation \
  --num_partitions 4 --hidden_features 128 \
  --epochs 60 --agg_epochs 30 --patience 8 --agg_patience 6 \
  --agg_dmodel 48 --agg_fusion cross --ablation none \
  --unlearn_rate 0.10 --seed 49 --profile_time
```

**Full-graph reference model**

```bash
python callosumnet.py \
  --datasets PeMS08 --model_type STGCN \
  --experiment_mode full_graph \
  --hidden_features 128 --epochs 60 --patience 8 \
  --unlearn_rate 0.00 --seed 40 --profile_time
```

**Number of partitions.** Change `--num_partitions` (for example 2, 4 or 8) together with `--hidden_features`:

```bash
python callosumnet.py --datasets PeMS08 --model_type STGCN \
  --experiment_mode subgraph_aggregation --num_partitions 8 --hidden_features 64 \
  --epochs 60 --agg_epochs 30 --patience 8 --agg_patience 6 \
  --agg_dmodel 48 --agg_fusion cross --ablation none \
  --unlearn_rate 0.10 --seed 61 --profile_time
```

**Ablations.** Start from the full command with `--unlearn_rate 0.00` and change the flags below:

| Variant | Flags |
|---|---|
| ESC only (subgraphs, no aggregator) | `--experiment_mode subgraph_only --ablation no_aggregation` |
| Token path only | `--agg_fusion token` |
| Ganglion path only (no token Transformer) | `--agg_fusion ganglion` |
| Lightweight token Transformer | `--agg_dmodel 32` |
| Smaller hidden size | `--hidden_features 60` |
| No meta-graph / ganglion regularization | `--lambda_1 0 --lambda_2 0` |

Other backbones: `--model_type ST-GAT`, `ST-GATV2` or `ST-SAGE`.

### Main arguments

| Argument | Default | Meaning |
|---|---|---|
| `--datasets` | `RWW,PeMS08,covid` | comma-separated dataset names |
| `--model_type` | `STGCN` | backbone: `STGCN`, `ST-GAT`, `ST-GATV2`, `ST-SAGE` |
| `--experiment_mode` | `subgraph_aggregation` | `full_graph`, `subgraph_only` or `subgraph_aggregation` |
| `--num_partitions` | 3 | number of subgraphs $M$ |
| `--hidden_features` | 64 | hidden size of each subgraph model |
| `--epochs` / `--patience` | 10 / 10 | subgraph training epochs and early-stopping patience |
| `--agg_epochs` / `--agg_patience` | 60 / 8 | aggregator (GGB) training epochs and patience |
| `--agg_dmodel` | 48 | Transformer width inside the aggregator |
| `--agg_fusion` | `cross` | `cross` (token + ganglion), `token` or `ganglion` |
| `--ablation` | `none` | `no_aggregation` disables the aggregator; `partition_m_K` sets $M=K$ |
| `--lambda_1` / `--lambda_2` | 5e-4 / 1e-3 | meta-graph edge regularization / ganglion embedding regularization |
| `--unlearn_rate` | 0.05 | fraction of nodes deleted after training (0 disables unlearning) |
| `--delete_first` | off | sample and delete the nodes before training instead of after |
| `--seed` | 61 | random seed |
| `--agg_mbatch`, `--eval_batch_size`, `--encode_batch_size` | 128, 128, 1024 | batch sizes for aggregator training, evaluation and embedding |
| `--auto_hidden` | off | scale `hidden_features` with the number of nodes |

### Outputs

`results/<timestamp>/` contains `experiment.log`, `results.xlsx` (MSE, MAE, RMSE, R², Trend F1 and TopoSim before and after unlearning), `run_record.xlsx`, `cut_edges.csv` (cut edges and $\Delta_{\text{cut}}$), `subgraph_mae.csv`, `param_count.csv`, the subgraph checkpoints `subgraph_p*_best.pth` and the adjacency matrices `sub_adj_p*.npy` and `agg_adj.npy`.

## Code map

| Paper component | Code (`callosumnet.py`) |
|---|---|
| Backbones | `STGCN`, `STGAT`, `STGATV2`, `STSAGE` |
| ESC: temporal correlation, backbone path, partition, $\Delta_{\text{cut}}$ | `OrigamiGraphPartitioner` (`compute_direction`, `fold_partition`, `quantify_cut_edges`) |
| ESC: isolated-node repair, K-Ring | `SubgraphAdjuster.add_virtual_edges` |
| GGB: key nodes, boundary nodes, ganglion nodes | `SubgraphAdjuster.find_key_nodes`, `identify_boundary_nodes`, `add_ganglion_nodes` |
| GGB: meta-graph, aggregator, fusion | `EnhancedGanglionAggregator`, `SubgraphAdjuster.add_virtual_agg_edges` |
| Two-stage training | `STGPC.train_subgraphs`, `EnhancedGanglionAggregator.train_aggregator` |
| Unlearning | `SubgraphAdjuster.generate_unlearn`, `unlearn_nodes`, `unlearn_agg_adj`; `STGPC.hot_swap_unlearn` |
| Experiment driver | `STGPC.run_experiment`, `main` |

## Citation

```bibtex
@inproceedings{guo2026callosumnet,
  title     = {Unlearning on Spatio-Temporal Graphs through Subgraph Virtual Edge Reconstruction},
  author    = {Guo, Qiming and Sun, Wenbo and Pan, Chen and Wang, Ye and Wang, Wenlu},
  booktitle = {Proceedings of the 34th ACM International Conference on Advances in Geographic Information Systems (SIGSPATIAL '26)},
  year      = {2026},
  address   = {Riverside, CA, USA},
  publisher = {ACM},
  doi       = {10.1145/3841645.3843433}
}
```

## License

MIT License, see [LICENSE](./LICENSE).

## Acknowledgment

This work was partially supported by NSF Awards No. 2318641 and No. 2112631.
