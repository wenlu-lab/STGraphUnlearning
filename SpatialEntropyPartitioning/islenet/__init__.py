"""IsleNet: Spatial Entropy based Partitioning for Spatiotemporal Graph Unlearning (SDM 2026)."""
from .data import STData, make_synthetic
from .encoders import BACKBONES, STEncoder
from .entropy import (EntropyReport, evaluate_partition, grid_regions, post_unlearning_entropy_bound,
                      spatial_entropy)
from .metrics import bounded_similarity, ratio_score, regression_metrics
from .model import IsleNet, IsleNetConfig, derive_seed
from .partition import Partition, edge_cut, entropy_guided_partition, force_directed_coords
from .trainer import evaluate, fit, train_scratch, unlearn
from .virtual_edges import VirtualEdgeLayer, build_virtual_edge_specs, pagerank, select_key_nodes

__version__ = "1.0.0"
