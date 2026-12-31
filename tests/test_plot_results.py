#!/usr/bin/env python3
"""Tests for scripts/plot_results.py against the real A2 results.

@spec docs/interface_contract.md (§6.2, §8)
Needs matplotlib (requirements.txt), so it is run by hand and not by CI.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import plot_results as pr  # noqa: E402

SUMMARY = pr.load_rows(ROOT / "results/a2/summary/a2_summary.csv")
RAW = pr.load_rows(ROOT / "results/a2/raw/a2_kmeans_runs.csv")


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
            {"seq", "seq_simd", "omp_critical", "omp_atomic", "omp_thread_local", "omp_fused_padded_simd", "mpi"},
        )
        self.assertEqual(len(set(pr.VARIANT_COLORS.values())), 7)
        self.assertEqual(len(set(pr.VARIANT_MARKERS.values())), 7)

    def test_errorbar_is_delta_from_median(self):
        row = {"t_compute_median_ms": "10", "t_compute_min_ms": "8", "t_compute_max_ms": "15"}
        self.assertEqual(pr.spread([row]), [[2.0], [5.0]])

    def test_perf_figures_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "not" / "yet" / "there"
            for fn in (pr.plot_scaling, pr.plot_schedule, pr.plot_contention, pr.plot_sweep_n,
                       pr.plot_sweep_d, pr.plot_sweep_k, pr.plot_sweep_d_synth, pr.plot_rss,
                       pr.plot_e18_scaling, pr.plot_e18_overhead):
                self.assertGreater(fn(SUMMARY, out_dir).stat().st_size, 10_000, fn.__name__)

    def test_tables_use_csv_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "new_dir" / "t.md"
            pr.write_tables(SUMMARY, RAW, out)
            data = out.read_bytes()
        self.assertNotIn(b"\r", data)
        text = data.decode("utf-8")
        for exp in ("E05", "E06", "E07", "E08", "E09", "E10", "E11", "E12", "E13", "E16", "E18"):
            self.assertIn(exp, text)
        self.assertIn("3357.1", text)  # E05 fused p=12, t_compute median
        self.assertIn("730.8", text)  # Peak RSS MiB (E11 N=5M, D=18)
        self.assertIn("synthetic_skewed_n1000000_d18_k32", text)  # E08
        self.assertIn("3500.5", text)  # E18 mpi K=128 p=8, t_compute median
        self.assertIn("200.5", text)   # E18 mpi K=128 p=8, t_comm median
        self.assertIn("366.9", text)   # E18 mpi K=128 p=8, Peak RSS MiB


SSE_DIR = ROOT / "results/a2/raw/sse"
SSE_HEADER = "exp_id,variant,init_method,seed,run_idx,iter,sse\n"
ALL_RUNS = {(m, s) for m in ("forgy", "kmeanspp") for s in range(42, 47)}


class TestInitAndConvergence(unittest.TestCase):
    def test_sse_curves_agree_with_raw_runs(self):
        seq = pr.load_sse_curves(SSE_DIR)
        fused = pr.load_sse_curves(SSE_DIR, "omp_fused_padded_simd")
        for variant, curves in (("seq", seq), ("omp_fused_padded_simd", fused)):
            runs = pr.e15_runs(RAW, variant)
            self.assertEqual(set(curves), ALL_RUNS)
            for key, c in curves.items():
                self.assertEqual(len(c), int(runs[key]["iters_done"]), (variant, key))
                self.assertTrue(all(b <= a * (1 + 1e-9) for a, b in zip(c, c[1:])), key)  # Lloyd
        for key in ALL_RUNS:
            self.assertAlmostEqual(fused[key][-1] / seq[key][-1], 1.0, delta=1e-6)

    def test_sse_filtered_and_sorted_by_iteration_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.csv").write_text(
                SSE_HEADER
                + "E15,seq,forgy,42,1,10,1.0\n"
                + "E15,seq,forgy,42,1,2,2.0\n"
                + "E15,seq,forgy,42,1,1,3.0\n"
                + "E15,seq,forgy,42,2,1,99.0\n"   # another repeat
                + "E14,seq,forgy,42,1,3,99.0\n",  # another experiment
                encoding="utf-8",
            )
            self.assertEqual(pr.load_sse_curves(Path(tmp)), {("forgy", 42): [3.0, 2.0, 1.0]})

    def test_sse_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a.csv", "b.csv"):
                (Path(tmp) / name).write_text(SSE_HEADER + "E15,seq,forgy,42,1,1,3.0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                pr.load_sse_curves(Path(tmp))

    def test_unconverged_runs_visible(self):
        for variant in ("seq", "omp_fused_padded_simd"):
            runs = pr.e15_runs(RAW, variant)
            self.assertEqual(set(runs), ALL_RUNS)
            self.assertEqual({k for k, r in runs.items() if r["converged"] == "0"},
                             ALL_RUNS - {("kmeanspp", 43)})

    def test_warmup_and_failed_runs_ignored(self):
        good = pr.e15_runs(RAW, "seq")[("forgy", 42)]
        noise = [dict(good, is_warmup="1", iters_done="1"), dict(good, status="TIMEOUT", iters_done="1")]
        self.assertEqual(pr.e15_runs(noise + RAW, "seq")[("forgy", 42)], good)

    def test_init_speedup_from_t_init(self):
        cases = {(c["n"], c["k"]): c for c in pr.init_cases(SUMMARY)}
        self.assertEqual(len(cases), 4)
        c = cases[(5000000, 128)]
        self.assertEqual(c["p"], 12)
        self.assertAlmostEqual(c["seq_ms"], 6697.3969)
        self.assertAlmostEqual(c["par1_ms"], 6484.2161)
        self.assertAlmostEqual(c["par_ms"], 1975.9501)

    def test_main_writes_everything_from_any_directory(self):
        before = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)  # default input paths must not depend on the cwd
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = pr.main(["--out-dir", "figs", "--tables", "t.md"])
            finally:
                os.chdir(before)
            self.assertEqual(rc, 0)
            self.assertEqual(len(list((Path(tmp) / "figs").glob("a2_*.png"))), 13)
            data = (Path(tmp) / "t.md").read_bytes()
        self.assertNotIn(b"\r", data)
        text = data.decode("utf-8")
        self.assertIn("## E14", text)
        self.assertIn("## E15", text)
        self.assertIn("## E18", text)
        self.assertIn("converged", text)
        self.assertIn("3.39", text)  # init speedup 6697.40 / 1975.95


if __name__ == "__main__":
    unittest.main()
