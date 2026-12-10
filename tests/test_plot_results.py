#!/usr/bin/env python3
"""Tests for scripts/plot_results.py against the real A2 results.

@spec docs/interface_contract.md (§6.2, §8)
Needs matplotlib (requirements.txt), so it is run by hand and not by CI.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import plot_results as pr  # noqa: E402

SUMMARY = pr.load_rows(ROOT / "results/summary/a2_summary.csv")
RAW = pr.load_rows(ROOT / "results/raw/a2_kmeans_runs.csv")


class TestData(unittest.TestCase):
    def test_real_summary_matches_raw(self):
        pr.check_summary_matches_raw(SUMMARY, RAW)

    def test_stale_summary_rejected(self):
        bad = [dict(r) for r in SUMMARY]
        bad[0]["t_compute_median_ms"] = "1.0"
        with self.assertRaisesRegex(ValueError, "t_compute_median_ms"):
            pr.check_summary_matches_raw(bad, RAW)

    def test_summary_row_set_and_columns_checked(self):
        cases = {
            "missing row": SUMMARY[1:],
            "duplicate key": SUMMARY + [SUMMARY[0]],
            "extra row": SUMMARY + [dict(SUMMARY[0], exp_id="E99")],
            "extra column": [dict(r, extra="1") for r in SUMMARY],
        }
        for name, bad in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                pr.check_summary_matches_raw(bad, RAW)

    def test_missing_or_timeout_rejected(self):
        with self.assertRaisesRegex(ValueError, "E99"):
            pr.select(SUMMARY, "E99")
        bad = [dict(r, status="TIMEOUT") for r in SUMMARY]
        with self.assertRaisesRegex(ValueError, "E07"):
            pr.select(bad, "E07")


if __name__ == "__main__":
    unittest.main()
