#!/usr/bin/env python3
"""Plot the A2 K-means results (E05-E16) from the measured CSV files.

@spec docs/interface_contract.md (§6.2, §8)
Usage: python scripts/plot_results.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import run_benchmarks as rb  # noqa: E402

Row = Dict[str, str]

KEY_COLUMNS = rb.A2_SUMMARY_COLUMNS[:15]


def load_rows(path: Path) -> List[Row]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _index_by_key(rows: Sequence[Row], name: str) -> Dict[tuple, Row]:
    index: Dict[tuple, Row] = {}
    for r in rows:
        key = tuple(r[c] for c in KEY_COLUMNS)
        if key in index:
            raise ValueError(f"{name}: duplicate row {key}")
        index[key] = r
    return index


def check_summary_matches_raw(summary: Sequence[Row], raw: Sequence[Row]) -> None:
    """Refuse to plot a summary that was not rebuilt after the last benchmark run."""
    columns = list(rb.A2_SUMMARY_COLUMNS)
    if any(list(r) != columns for r in summary):
        raise ValueError("summary columns differ from run_benchmarks.A2_SUMMARY_COLUMNS")
    have = _index_by_key(summary, "summary")
    want = _index_by_key(rb.build_a2_summary(raw), "rebuilt from raw")
    if have.keys() != want.keys():
        raise ValueError(
            f"summary rows differ from raw: missing {sorted(want.keys() - have.keys())[:3]}, "
            f"extra {sorted(have.keys() - want.keys())[:3]}"
        )
    for key, row in have.items():
        for c in columns:
            expected = str(want[key].get(c, ""))
            if row[c] != expected:
                raise ValueError(f"summary is stale: {key} {c} = {row[c]!r}, raw gives {expected!r}")


def select(summary: Sequence[Row], exp_id: str, **filters: str) -> List[Row]:
    rows = [
        r for r in summary
        if r["exp_id"] == exp_id and all(r[c] == v for c, v in filters.items())
    ]
    if not rows:
        raise ValueError(f"{exp_id}: no rows match {filters}")
    bad = [r for r in rows if r["status"] != "OK"]
    if bad:
        raise ValueError(f"{exp_id}: {bad[0]['variant']} has status {bad[0]['status']}")
    return rows
