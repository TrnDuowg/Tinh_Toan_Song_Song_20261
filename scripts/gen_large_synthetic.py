#!/usr/bin/env python3
"""Sinh dữ liệu K-means tổng hợp (docs/interface_contract.md, mục 2.3).

--dist uniform: ~N/K điểm mỗi cụm.
--dist skewed : trọng số cụm w_k ~ 1/(k+1), cụm 0 rất lớn (thí nghiệm E08).
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

from binfmt import write_bin


def cluster_sizes(n, k, dist):
    if dist == "uniform":
        sizes = np.full(k, n // k, dtype=np.int64)
        sizes[: n % k] += 1
        return sizes
    w = 1.0 / (np.arange(k, dtype=np.float64) + 1.0)
    w /= w.sum()
    sizes = np.floor(w * n).astype(np.int64)
    # Chia phần dư theo thứ tự cụm lớn trước để tổng đúng bằng n.
    sizes[: n - int(sizes.sum())] += 1
    return sizes


def generate(dist, n, d, k, std, seed):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-10.0, 10.0, size=(k, d))
    sizes = cluster_sizes(n, k, dist)
    labels = np.repeat(np.arange(k), sizes)
    pts = centers[labels] + rng.normal(0.0, std, size=(n, d))
    return pts[rng.permutation(n)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dist", choices=["uniform", "skewed"], default="uniform")
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--d", type=int, default=12)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--std", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.n < 1 or a.d < 1 or a.k < 1 or a.k > a.n or not math.isfinite(a.std) or a.std < 0.0:
        p.error("cần n >= 1, d >= 1, 1 <= k <= n, std >= 0")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write_bin(a.out, generate(a.dist, a.n, a.d, a.k, a.std, a.seed))
    print(f"da ghi {a.out}: dist={a.dist} n={a.n} d={a.d} k={a.k}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
