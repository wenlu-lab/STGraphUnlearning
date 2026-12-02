"""Convert a PeMS dataset in the common ASTGCN layout to the IsleNet .npz format.

Input : PEMS08.npz (key "data", shape (T, N, F)) and PEMS08.csv (columns from,to,cost)
Output: an .npz with data (T, N, F) and adj (N, N); no coordinates, so IsleNet
        derives force-directed coordinates for the spatial entropy grid.

    python tools/prepare_pems.py --npz raw/PEMS08.npz --csv raw/PEMS08.csv --out data/PEMS08.npz
"""
import argparse
import csv

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = np.load(args.npz)["data"].astype(np.float32)
    n = data.shape[1]
    adj = np.zeros((n, n), dtype=np.float32)
    with open(args.csv) as f:
        for row in csv.DictReader(f):
            i, j = int(row["from"]), int(row["to"])
            adj[i, j] = adj[j, i] = 1.0
    np.savez_compressed(args.out, data=data, adj=adj)
    print(f"saved {args.out}: data {data.shape}, {int(adj.sum() // 2)} edges")


if __name__ == "__main__":
    main()
