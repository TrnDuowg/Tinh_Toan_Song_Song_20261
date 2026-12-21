"""T14 checks against the official A1 dataset, without invoking benchmark binaries."""

import contextlib
import io
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/a1_t13_t38_20261221_154342"
sys.path.insert(0, str(ROOT / "scripts"))

import plot_results as plot
import summarize_a1 as a1


class TestA1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = plot.load_rows(SOURCE / "raw/a1_dot_runs.csv")
        cls.reference = plot.load_rows(SOURCE / "summary/a1_summary.csv")
        cls.metadata, cls.quality = a1.read_metadata(SOURCE)
        cls.rows = a1.summarize(cls.raw, cls.metadata, cls.quality)

    def test_official_summary_and_baselines(self):
        a1.check_reference(self.rows, self.reference)
        self.assertEqual(len(self.rows), 111)
        self.assertEqual(sum(int(row["num_runs"]) for row in self.rows), 777)
        seq = {r["exp_id"]: r["t_compute_median_ms"] for r in self.rows if r["variant"] == "seq"}
        for row in self.rows:
            exp = row["exp_id"]
            baseline = "E03" if exp == "E04" else exp
            p = int(row["threads"])
            time = row["t_compute_median_ms"]
            self.assertEqual(row["baseline_exp_id"], baseline)
            self.assertAlmostEqual(row["speedup_vs_seq_median"], seq[baseline] / time)
            self.assertAlmostEqual(row["efficiency_pct"], 100 * seq[baseline] / time / p)
            self.assertAlmostEqual(float(row["cost_median"]), p * time)

    def test_measured_spread_rss_and_bandwidth(self):
        row = next(r for r in self.rows if (r["exp_id"], r["variant"], r["threads"]) == ("E17", "mpi", "16"))
        trials = [r for r in self.raw if a1.key(r) == a1.key(row) and r["is_warmup"] == "0"]
        for phase in a1.PHASES:
            times = [float(r[f"t_{phase}_ms"]) for r in trials]
            q1, _, q3 = statistics.quantiles(times, method="inclusive")
            for field, expected in (("q1", q1), ("q3", q3), ("iqr", q3 - q1),
                                    ("min", min(times)), ("max", max(times)),
                                    ("median", statistics.median(times)), ("std", statistics.stdev(times))):
                self.assertAlmostEqual(row[f"t_{phase}_{field}_ms"], expected)
        self.assertEqual(float(row["peak_rss_max_mib"]), max(int(r["peak_rss_bytes"]) for r in trials) / 2**20)
        self.assertEqual(float(row["bandwidth_median_gbps"]),
                         statistics.median(float(r["bandwidth_gbps"]) for r in trials))

    def test_rejects_duplicate_missing_and_nonfinite_runs(self):
        invalid = (
            (self.raw + [self.raw[0]], "duplicate"),
            (self.raw[1:], "Incomplete"),
            ([dict(self.raw[0], t_compute_ms="nan"), *self.raw[1:]], "nonfinite"),
        )
        for rows, error in invalid:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                a1.summarize(rows, self.metadata, self.quality)

    def test_rejects_stale_summary(self):
        stale = [dict(self.reference[0], t_compute_median_ms="123"), *self.reference[1:]]
        with self.assertRaisesRegex(ValueError, "t_compute_median_ms"):
            a1.check_reference(self.rows, stale)

    def test_efficiency_curves_use_only_openmp_and_all_workers(self):
        fig = plot._a1_scaling(self.rows, "efficiency_pct", "Efficiency", "%", "A1 test")
        try:
            for exp, ax in zip(a1.SWEEP, fig.axes):
                self.assertEqual(list(ax.get_xticks()), list(a1.WORKERS))
                self.assertEqual(len(ax.lines), 3)
                for variant, line in zip(a1.OMP, ax.lines):
                    expected = [r["efficiency_pct"] for r in self.rows
                                if (r["exp_id"], r["variant"]) == (exp, variant)]
                    self.assertEqual(list(line.get_ydata()), expected)
                    self.assertEqual(list(line.get_xdata()), list(a1.WORKERS))
        finally:
            plot.plt.close(fig)

    def test_cli_exports_a1_only(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            self.assertEqual(plot.main(["--a1-dir", str(SOURCE), "--a1-output", tmp]), 0)
            figures = out / "figures"
            for number in range(1, 8):
                stem = f"A1_{number:02}"
                self.assertTrue((figures / f"{stem}.pdf").read_bytes().startswith(b"%PDF-"))
                with Image.open(figures / f"{stem}.png") as img:
                    self.assertGreaterEqual(round(img.info["dpi"][0]), 300)
            self.assertEqual(len(list(figures.iterdir())), 14)
            tables = out / "tables"
            for name, count in (("a1_summary", 111), ("a1_fastest", 15), ("a1_false_sharing_padding", 16),
                                ("a1_mpi_openmp", 8), ("a1_dispersion", 341)):
                self.assertEqual(len(plot.load_rows(tables / f"{name}.csv")), count)
                self.assertIn(r"\begin{longtable}", (tables / f"{name}.tex").read_text(encoding="utf-8"))
            self.assertEqual(len(list(tables.iterdir())), 10)


if __name__ == "__main__":
    unittest.main()
