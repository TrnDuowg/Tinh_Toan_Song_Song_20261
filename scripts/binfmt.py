"""Ghi/đọc tệp .bin chuẩn của dự án (docs/interface_contract.md, mục 2)."""
import hashlib
import struct

import numpy as np

HEADER = struct.Struct("<4sIQQ")  # magic, version, num_points, num_dims (24 byte)
MAGIC = b"TTSS"
VERSION = 1


def write_bin(path, arr):
    """Ghi ma trận (N, D) float64 little-endian kèm header 24 byte."""
    arr = np.ascontiguousarray(arr, dtype="<f8")
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("ma trận phải có dạng (N, D) với N, D >= 1")
    if not np.isfinite(arr).all():
        raise ValueError("dữ liệu chứa NaN/Inf")
    with open(path, "wb") as f:
        f.write(HEADER.pack(MAGIC, VERSION, arr.shape[0], arr.shape[1]))
        arr.tofile(f)  # ghi trực tiếp, không tạo bản sao bytes


def read_bin(path):
    """Đọc và kiểm tra tệp .bin; trả về mảng (N, D) float64."""
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < HEADER.size:
        raise ValueError("tệp ngắn hơn header 24 byte")
    magic, version, n, d = HEADER.unpack_from(raw, 0)
    if magic != MAGIC or version != 1 or n < 1 or d < 1:
        raise ValueError("header không hợp lệ")
    if len(raw) != HEADER.size + n * d * 8:
        raise ValueError("kích thước tệp không khớp header")
    arr = np.frombuffer(raw, dtype="<f8", offset=HEADER.size).reshape(n, d)
    if not np.isfinite(arr).all():
        raise ValueError("dữ liệu chứa NaN/Inf")
    return arr


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
