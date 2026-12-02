"""Run IsleNet: partition, two-stage training, unlearning, evaluation.

Examples
--------
Smoke test on a synthetic spatial graph:
    python main.py --synthetic --epochs 5

A real dataset (see README for the .npz format), 10% unlearning, 5 seeds,
with the Scratch-100% / Scratch-90% baselines:
    python main.py --data data/PEMS08.npz --backbone stgcn --num_parts 4 \
        --unlearn_ratio 0.1 --seeds 0 1 2 3 4 --scratch --out results/pems08_stgcn.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import numpy as np
import torch

from islenet import (IsleNet, IsleNetConfig, STData, bounded_similarity, evaluate, fit, make_synthetic,
                     ratio_score, train_scratch, unlearn)
from islenet.partition import edge_cut


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help=".npz with data (T,N,F), adj (N,N), optional coords (N,2)")
    src.add_argument("--synthetic", action="store_true", help="use a synthetic random geometric graph")
    ap.add_argument("--synthetic_nodes", type=int, default=60)
    ap.add_argument("--input_len", type=int, default=12)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--target_feature", type=int, default=0)
    ap.add_argument("--backbone", default="stgcn", choices=["stgcn", "stgat", "stgatv2", "stsage"])
    ap.add_argument("--num_parts", type=int, default=4, help="M")
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--grid", type=int, nargs=2, default=[10, 10])
    ap.add_argument("--fallback", default="best", choices=["best", "random"],
                    help="if the entropy criterion fails after redistribution: keep the best spectral "
                         "partition (default) or use a size-balanced random partition (paper text)")
    ap.add_argument("--receivers", default="subgraph", choices=["subgraph", "keynodes", "endpoints"])
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--edge_dim", type=int, default=32)
    ap.add_argument("--ve_l2", type=float, default=1e-4)
    ap.add_argument("--lr_stage1", type=float, default=1e-3)
    ap.add_argument("--lr_stage2", type=float, default=5e-4)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=100, help="max epochs per stage")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--unlearn_ratio", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--scratch", action="store_true", help="also train Scratch-100%% and Scratch-(1-r)%%")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=None, help="write results JSON here")
    return ap.parse_args(argv)


def load(args, seed):
    kw = dict(input_len=args.input_len, horizon=args.horizon, target_feature=args.target_feature)
    if args.synthetic:
        return make_synthetic(args.synthetic_nodes, seed=0, **kw)
    return STData.from_npz(args.data, **kw)


def run_seed(args, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = IsleNetConfig(
        num_parts=args.num_parts, eps=args.eps, tau=args.tau, grid_size=tuple(args.grid), fallback=args.fallback,
        backbone=args.backbone, hidden_dim=args.hidden_dim, receivers=args.receivers, beta=args.beta,
        edge_dim=args.edge_dim, ve_l2=args.ve_l2, lr_stage1=args.lr_stage1, lr_stage2=args.lr_stage2,
        batch_size=args.batch_size, max_epochs_stage1=args.epochs, max_epochs_stage2=args.epochs,
        patience=args.patience, seed=seed)
    data = load(args, seed)
    res = {"seed": seed, "config": cfg.to_dict(), "num_nodes": data.N}

    model = IsleNet.from_data(cfg, data)
    res["partition"] = model.partition.summary()
    res["partition"]["edge_cut"] = edge_cut(data.adj, model.parts)
    logging.info("partition: method=%s sizes=%s normalized entropy=%.3f",
                 res["partition"]["method"], res["partition"]["sizes"], res["partition"]["normalized_entropy"])

    res["train"] = fit(model, data, cfg)
    res["islenet_before"] = evaluate(model, data)

    if args.scratch:
        _, s = train_scratch(data, cfg)
        res["scratch_full"] = s

    rng = np.random.default_rng(seed)
    n_forget = int(round(args.unlearn_ratio * data.N))
    forget = np.sort(rng.choice(data.N, size=n_forget, replace=False))
    res["forget_nodes"] = forget.tolist()
    if n_forget:
        res["unlearn"] = unlearn(model, forget, data, cfg)
        res["islenet_after"] = evaluate(model, data)
        if args.scratch:
            _, s = train_scratch(data, cfg)          # data now holds G' only
            res["scratch_retrained"] = s
    return res


def summarize(results):
    def agg(key, metric="MAE"):
        vals = [r[key][metric] if "test" not in r[key] else r[key]["test"][metric]
                for r in results if key in r]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else None

    out = {}
    for key in ["islenet_before", "islenet_after", "scratch_full", "scratch_retrained"]:
        m = agg(key)
        if m:
            out[key] = {"MAE_mean": m[0], "MAE_std": m[1], "R2_mean": agg(key, "R2")[0]}
    if "scratch_full" in out:
        mb, ms = out["islenet_before"]["MAE_mean"], out["scratch_full"]["MAE_mean"]
        out["similarity_0pct"] = {"bounded": bounded_similarity(mb, ms), "ratio": ratio_score(mb, ms)}
    if "scratch_retrained" in out and "islenet_after" in out:
        ma, ms = out["islenet_after"]["MAE_mean"], out["scratch_retrained"]["MAE_mean"]
        out["similarity_unlearned"] = {"bounded": bounded_similarity(ma, ms), "ratio": ratio_score(ma, ms)}
    un = [r["unlearn"]["unlearn_seconds"] for r in results if "unlearn" in r]
    tr = [r["train"]["train_seconds"] for r in results]
    out["train_seconds_mean"] = float(np.mean(tr))
    if un:
        out["unlearn_seconds_mean"] = float(np.mean(un))
    sc = [r["scratch_retrained"]["seconds"] for r in results if "scratch_retrained" in r]
    if sc and un:
        out["speedup_vs_full_retrain"] = float(np.mean(sc) / np.mean(un))
    return out


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    if args.threads:
        torch.set_num_threads(args.threads)
    results = [run_seed(args, s) for s in args.seeds]
    summary = summarize(results)
    print(json.dumps(summary, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"summary": summary, "runs": results}, f, indent=2, default=float)
    return summary


if __name__ == "__main__":
    main()
