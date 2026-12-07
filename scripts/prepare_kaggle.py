#!/usr/bin/env python3
"""Tiền xử lý Electric Motor Temperature (docs/interface_contract.md, mục 2.3).

Bỏ cột profile_id, Z-score (ddof=0) một lần trên toàn bộ dòng sạch, trộn toàn
cục một lần theo seed, rồi ghi các bản cắt tiền tố [:N, :D] ra .bin.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from binfmt import sha256_file, write_bin

FEATURES = ["u_q", "coolant", "stator_winding", "u_d", "stator_tooth",
            "motor_speed", "i_d", "i_q", "pm", "stator_yoke", "ambient",
            "torque"]
# Các mức N cắt sẵn dùng cho E05-E13 (bản đầy đủ luôn được ghi).
SLICE_N = [100_000, 500_000, 1_000_000]
SLICE_D = [4, 8]


def load_features(csv_path):
    df = pd.read_csv(csv_path)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise SystemExit(f"thiếu cột: {missing}")
    if len(df) < 1:
        raise SystemExit("tệp CSV không có dòng dữ liệu")
    try:
        arr = df[FEATURES].to_numpy(dtype=np.float64)
    except ValueError as err:
        raise SystemExit(f"có ô không phải số: {err}")
    if not np.isfinite(arr).all():
        raise SystemExit("dữ liệu có NaN/Inf/ô rỗng")
    return arr


def zscore(arr):
    mean = arr.mean(axis=0)
    std = arr.std(axis=0, ddof=0)
    out = np.zeros_like(arr)
    ok = std > 1e-12
    out[:, ok] = (arr[:, ok] - mean[ok]) / std[ok]
    return out, mean, std


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-csv", default="data/raw/measures_v2.csv")
    p.add_argument("--out-dir", default="data/processed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-out", default=None,
                   help="xuất mẫu < 1 MB (vd. data/sample/motor_sample.bin)")
    a = p.parse_args(argv)

    arr = load_features(a.raw_csv)
    z, mean, std = zscore(arr)
    rng = np.random.default_rng(a.seed)
    z = z[rng.permutation(len(z))]

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_full, d_full = z.shape
    written = {}
    full = out / f"electric_motor_n{n_full}_d{d_full}.bin"
    write_bin(full, z)
    written[full.name] = sha256_file(full)
    for n in SLICE_N:
        if n < n_full:
            f = out / f"electric_motor_n{n}_d{d_full}.bin"
            write_bin(f, z[:n])
            written[f.name] = sha256_file(f)
    n_d = min(1_000_000, n_full)
    for d in SLICE_D:
        f = out / f"electric_motor_n{n_d}_d{d}.bin"
        write_bin(f, z[:n_d, :d])
        written[f.name] = sha256_file(f)

    stats = {"N": int(n_full), "D": int(d_full), "seed": a.seed,
             "features": FEATURES, "mean": mean.tolist(), "std": std.tolist(),
             "sha256": written}
    (out / "electric_motor_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8")

    if a.sample_out:
        sample = Path(a.sample_out)
        sample.parent.mkdir(parents=True, exist_ok=True)
        write_bin(sample, z[:2000])  # 2000 x 12 x 8 = 192 KB < 1 MB
    print(f"da ghi {len(written)} tep .bin vao {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
