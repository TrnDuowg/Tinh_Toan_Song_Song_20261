#!/usr/bin/env python3
"""Tiền xử lý bộ dữ liệu SUSY (docs/interface_contract.md, mục 2.3).

Đọc 18 cột đặc trưng vật lý (bỏ cột 0 nhãn phân lớp), chuẩn hóa Z-score (ddof=0)
một lần trên toàn bộ 5,000,000 dòng sạch, trộn toàn cục một lần theo seed,
rồi ghi các bản cắt tiền tố [:N, :D] ra tệp nhị phân .bin 24-byte header.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from binfmt import sha256_file, write_bin

FEATURES = [
    "lepton_1_pT",
    "lepton_1_eta",
    "lepton_1_phi",
    "lepton_2_pT",
    "lepton_2_eta",
    "lepton_2_phi",
    "missing_energy_magnitude",
    "missing_energy_phi",
    "MET_rel",
    "axial_MET",
    "M_R",
    "M_TR_2",
    "R",
    "MT2",
    "S_R",
    "M_Delta_R",
    "dPhi_r_b",
    "cos_theta_r1",
]
# Các mức N, D cắt sẵn dùng cho E05-E15 & E18 (bản đầy đủ 5M x 18 luôn được ghi).
SLICE_N = [100_000, 500_000, 1_000_000]
SLICE_D = [4, 8, 12]


def load_features(csv_path):
    path = Path(csv_path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        first_line = f.readline().strip()
    if not first_line:
        raise SystemExit("tệp CSV không có dòng dữ liệu")
    first_tok = first_line.split(",")[0].strip()
    try:
        float(first_tok)
        header = None
    except ValueError:
        header = 0
    try:
        df = pd.read_csv(
            csv_path,
            header=header,
            usecols=list(range(1, 1 + len(FEATURES))),
            dtype=np.float64,
        )
    except ValueError as err:
        raise SystemExit(f"dữ liệu không hợp lệ hoặc thiếu cột: {err}")
    if df.shape[1] != len(FEATURES):
        raise SystemExit(f"cần {len(FEATURES)} cột đặc trưng, nhận {df.shape[1]}")
    if len(df) < 1:
        raise SystemExit("tệp CSV không có dòng dữ liệu")
    arr = df.to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(arr).all():
        raise SystemExit("dữ liệu có NaN/Inf/ô rỗng")
    return arr


def zscore(arr):
    mean = arr.mean(axis=0)
    std = arr.std(axis=0, ddof=0)
    ok = std > 1e-12
    arr -= mean
    arr[:, ok] /= std[ok]
    if not ok.all():
        arr[:, ~ok] = 0.0
    return arr, mean, std


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-csv", default="data/raw/supersymmetry_dataset.csv")
    p.add_argument("--out-dir", default="data/processed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--sample-out",
        default=None,
        help="xuất mẫu < 1 MB (vd. data/sample/susy_sample.bin)",
    )
    a = p.parse_args(argv)

    arr = load_features(a.raw_csv)
    arr, mean, std = zscore(arr)
    rng = np.random.default_rng(a.seed)
    z = arr[rng.permutation(len(arr))]
    del arr

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_full, d_full = z.shape
    written = {}
    full = out / f"susy_n{n_full}_d{d_full}.bin"
    write_bin(full, z)
    written[full.name] = sha256_file(full)
    for n in SLICE_N:
        if n < n_full:
            f = out / f"susy_n{n}_d{d_full}.bin"
            write_bin(f, z[:n])
            written[f.name] = sha256_file(f)
    n_d = min(1_000_000, n_full)
    for d in SLICE_D:
        if d < d_full:
            f = out / f"susy_n{n_d}_d{d}.bin"
            write_bin(f, z[:n_d, :d])
            written[f.name] = sha256_file(f)

    stats = {
        "dataset": "SUSY",
        "N": int(n_full),
        "D": int(d_full),
        "seed": a.seed,
        "features": FEATURES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "sha256": written,
    }
    (out / "susy_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )

    if a.sample_out:
        sample = Path(a.sample_out)
        sample.parent.mkdir(parents=True, exist_ok=True)
        write_bin(sample, z[:2000])  # 2000 x 18 x 8 + 24 = 288,024 B < 1 MB
    print(f"da ghi {len(written)} tep .bin vao {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
