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


class TestPerf(unittest.TestCase):
    def test_series_has_one_row_per_x(self):
        s = pr.series(pr.select(SUMMARY, "E05", variant="omp_thread_local"), "threads")
        self.assertEqual([r["threads"] for r in s["omp_thread_local"]], ["1", "2", "4", "8", "12"])
        with self.assertRaises(ValueError):  # 2 datasets x 3 schedules share one p
            pr.series(pr.select(SUMMARY, "E08"), "threads")

    def test_every_variant_has_its_own_color(self):
        self.assertEqual(
            set(pr.VARIANT_COLORS),
            {"seq", "seq_simd", "omp_critical", "omp_atomic", "omp_thread_local", "omp_fused_padded_simd"},
        )
        self.assertEqual(len(set(pr.VARIANT_COLORS.values())), 6)

    def test_errorbar_is_delta_from_median(self):
        row = {"t_compute_median_ms": "10", "t_compute_min_ms": "8", "t_compute_max_ms": "15"}
        self.assertEqual(pr.spread([row]), [[2.0], [5.0]])

    def test_perf_figures_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "not" / "yet" / "there"
            for fn in (pr.plot_scaling, pr.plot_schedule, pr.plot_contention, pr.plot_sweep_n,
                       pr.plot_sweep_d, pr.plot_sweep_k, pr.plot_sweep_d_synth, pr.plot_rss):
                self.assertGreater(fn(SUMMARY, out_dir).stat().st_size, 10_000, fn.__name__)

    def test_tables_use_csv_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "new_dir" / "t.md"
            pr.write_tables(SUMMARY, RAW, out)
            data = out.read_bytes()
        self.assertNotIn(b"\r", data)
        text = data.decode("utf-8")
        for exp in ("E05", "E06", "E07", "E08", "E09", "E10", "E11", "E12", "E13", "E16"):
            self.assertIn(exp, text)
        self.assertIn("463.9", text)  # E05 fused p=12, t_compute median
        self.assertIn("105.3", text)  # Peak RSS MiB
        self.assertIn("synthetic_skewed_n1000000_d12_k32", text)  # E08


if __name__ == "__main__":
    unittest.main()
