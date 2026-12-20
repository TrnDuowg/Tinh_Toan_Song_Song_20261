#!/usr/bin/env python3
"""E2E binary tests for kmeans_cli and unit tests for scripts/run_benchmarks.py.

@spec docs/interface_contract.md (§5.2, §5.3, §6.1, §6.2)
Uses Python 3 standard library only so it runs on both Windows and Linux CI.
"""

from __future__ import annotations

import csv
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_benchmarks as rb  # noqa: E402

SAMPLE_BIN = REPO_ROOT / "data" / "sample" / "susy_sample.bin"
EXPECTED_JSON_KEYS = {
    "problem", "variant", "init_method", "init_parallel", "mode", "max_iter",
    "tol", "schedule", "chunk", "n", "d", "k", "threads", "seed",
    "iters_done", "converged", "t_io_ms", "t_init_ms", "t_assign_ms",
    "t_update_ms", "t_comm_ms", "t_compute_ms", "t_total_ms",
    "ms_per_iter", "final_sse", "peak_rss_bytes",
}


def cli_exe(target: str) -> Path:
    suffix = ".exe" if sys.platform == "win32" else ""
    name = "kmeans_mpi_cli" if target == "mpi" else "kmeans_cli"
    return REPO_ROOT / "bin" / target / f"{name}{suffix}"


def write_raw_bin(path: Path, magic: bytes, version: int, n: int, d: int, values: list[float]) -> None:
    header = struct.pack("<4sIQQ", magic, version, n, d)
    payload = struct.pack(f"<{len(values)}d", *values) if values else b""
    path.write_bytes(header + payload)


def strict_json_loads(text: str) -> dict:
    def reject_nonfinite(tok: str) -> None:
        raise ValueError(f"Non-standard JSON constant emitted: {tok}")

    obj = json.loads(text, parse_constant=reject_nonfinite)
    if not isinstance(obj, dict):
        raise AssertionError(f"Expected JSON dict, got {type(obj)}")
    return obj


class KMeansCliE2ETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = rb.ensure_runtime_env()
        if sys.platform != "win32":
            cls.env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
            cls.env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")

    def require_target(self, target: str) -> None:
        path = cli_exe(target)
        if not path.is_file():
            self.skipTest(f"Missing built binary {path}")

    def run_cli(self, target: str, args: list[str]) -> subprocess.CompletedProcess[str]:
        self.require_target(target)
        return subprocess.run(
            [str(cli_exe(target)), *args],
            cwd=REPO_ROOT,
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )

    def run_mpi_cli(self, np: int, args: list[str]) -> subprocess.CompletedProcess[str]:
        self.require_target("mpi")
        try:
            mpiexec = rb.find_mpiexec(self.env)
        except FileNotFoundError:
            self.skipTest("mpiexec not found")
        return subprocess.run(
            [mpiexec, "-n", str(np), str(cli_exe("mpi")), *args],
            cwd=REPO_ROOT,
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )

    def assert_valid_json_payload(
        self,
        data: dict,
        variant: str,
        init_m: str,
        init_omp: bool,
        mode: str,
        max_iter: int,
        tol: float,
        schedule: str,
        chunk: int,
        n: int,
        d: int,
        k: int,
        threads: int,
        seed: int,
        allow_nonzero_comm: bool = False,
    ) -> None:
        self.assertEqual(set(data.keys()), EXPECTED_JSON_KEYS)
        for int_key in ("max_iter", "chunk", "n", "d", "k", "threads", "seed", "iters_done", "peak_rss_bytes"):
            self.assertIs(type(data[int_key]), int, msg=f"{int_key} must be int")
        for bool_key in ("init_parallel", "converged"):
            self.assertIs(type(data[bool_key]), bool, msg=f"{bool_key} must be bool")
        for float_key in (
            "tol", "t_io_ms", "t_init_ms", "t_assign_ms", "t_update_ms",
            "t_comm_ms", "t_compute_ms", "t_total_ms", "ms_per_iter", "final_sse",
        ):
            self.assertIsInstance(data[float_key], (int, float), msg=f"{float_key} must be numeric")
            self.assertTrue(math.isfinite(float(data[float_key])), msg=f"{float_key} must be finite")
            self.assertGreaterEqual(float(data[float_key]), 0.0, msg=f"{float_key} < 0")

        self.assertEqual(data["problem"], "A2-KMeans")
        self.assertEqual(data["variant"], variant)
        self.assertEqual(data["init_method"], init_m)
        self.assertEqual(data["init_parallel"], init_omp)
        self.assertEqual(data["mode"], mode)
        self.assertEqual(data["max_iter"], max_iter)
        self.assertAlmostEqual(float(data["tol"]), tol, places=15)
        self.assertEqual(data["schedule"], schedule)
        self.assertEqual(data["chunk"], chunk)
        self.assertEqual(data["n"], n)
        self.assertEqual(data["d"], d)
        self.assertEqual(data["k"], k)
        self.assertEqual(data["threads"], threads)
        self.assertEqual(data["seed"], seed)
        if not allow_nonzero_comm:
            self.assertEqual(float(data["t_comm_ms"]), 0.0)
        self.assertGreater(data["peak_rss_bytes"], 0)
        self.assertAlmostEqual(
            float(data["t_total_ms"]),
            float(data["t_io_ms"]) + float(data["t_init_ms"]) + float(data["t_compute_ms"]),
            delta=1e-4,
        )
        self.assertGreaterEqual(
            float(data["t_compute_ms"]) + 1e-9,
            float(data["t_assign_ms"]) + float(data["t_update_ms"]) + float(data["t_comm_ms"]),
        )
        expected_mpi = float(data["t_compute_ms"]) / data["iters_done"] if data["iters_done"] > 0 else 0.0
        self.assertAlmostEqual(float(data["ms_per_iter"]), expected_mpi, delta=1e-5)

    def test_json_and_sse_log_truncation_across_targets(self) -> None:
        cases = [
            ("seq", "seq", 1, "forgy", "0", "static", 0),
            ("seq_simd", "seq_simd", 1, "kmeanspp", "0", "static", 0),
            ("omp", "omp_critical", 2, "forgy", "0", "dynamic", 4),
            ("omp", "omp_thread_local", 4, "kmeanspp", "1", "guided", 8),
            ("omp", "omp_fused_padded_simd", 4, "forgy", "1", "static", 0),
            ("debug", "omp_atomic", 2, "forgy", "0", "static", 0),
        ]
        if cli_exe("asan").is_file():
            cases.append(("asan", "omp_fused_padded_simd", 2, "forgy", "0", "static", 0))

        with tempfile.TemporaryDirectory() as tmp:
            sse_path = Path(tmp) / "sse.csv"

            for target, variant, threads, init_m, init_omp, sched, chunk in cases:
                # Pre-fill with > 1 KB stale data to genuinely prove std::ios::trunc on 2-iter writes.
                sse_path.write_text("stale,header,col3,col4\n" + ("1,9999.123456789,10,1.5\n" * 40), encoding="utf-8")

                proc = self.run_cli(target, [
                    f"--input={SAMPLE_BIN}",
                    f"--variant={variant}",
                    "--k=8",
                    "--n=400",
                    "--d=6",
                    f"--init={init_m}",
                    f"--init-omp={init_omp}",
                    "--mode=fixed_iter",
                    "--max-iter=2",
                    "--tol=1e-6",
                    "--seed=42",
                    f"--threads={threads}",
                    f"--schedule={sched}",
                    f"--chunk={chunk}",
                    f"--sse-log={sse_path}",
                    "--json",
                ])
                self.assertEqual(proc.returncode, 0, msg=f"{target}/{variant} stderr={proc.stderr}")
                data = strict_json_loads(proc.stdout)
                self.assert_valid_json_payload(
                    data, variant, init_m, init_omp == "1", "fixed_iter", 2, 1e-6,
                    sched, chunk, 400, 6, 8, threads, 42,
                )
                self.assertEqual(data["iters_done"], 2)
                self.assertIs(data["converged"], False)

                raw_bytes = sse_path.read_bytes()
                self.assertNotIn(b"\r", raw_bytes)
                lines = raw_bytes.decode("utf-8").splitlines()
                self.assertEqual(lines[0], "iter,sse,changed_points,iter_ms")
                self.assertEqual(len(lines), 3)
                parsed_rows = [line.split(",") for line in lines[1:]]
                self.assertEqual([int(r[0]) for r in parsed_rows], [1, 2])
                self.assertEqual(int(parsed_rows[0][2]), 400)
                for row in parsed_rows:
                    self.assertGreaterEqual(float(row[1]), 0.0)
                    self.assertGreaterEqual(float(row[3]), 0.0)
                self.assertAlmostEqual(float(parsed_rows[-1][1]), float(data["final_sse"]), places=9)

    def test_tol_mode_convergence_non_convergence_and_summary_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            easy_bin = tdir / "easy.bin"
            # Two tight, well-separated clusters: converges in 2 iterations (changed_points == 0 on iter 2).
            write_raw_bin(easy_bin, b"TTSS", 1, 6, 1, [0.0, 0.1, -0.1, 100.0, 100.1, 99.9])
            sse_path = tdir / "tol_sse.csv"

            proc_conv = self.run_cli("omp", [
                "--input", str(easy_bin),
                "--variant", "omp_thread_local",
                "--k", "2",
                "--init", "kmeanspp",
                "--init-omp", "1",
                "--mode", "tol",
                "--max-iter", "20",
                "--tol", "1e-6",
                "--threads", "2",
                "--sse-log", str(sse_path),
                "--json",
            ])
            self.assertEqual(proc_conv.returncode, 0, msg=proc_conv.stderr)
            d_conv = strict_json_loads(proc_conv.stdout)
            self.assert_valid_json_payload(
                d_conv, "omp_thread_local", "kmeanspp", True, "tol", 20, 1e-6,
                "static", 0, 6, 1, 2, 2, 42,
            )
            self.assertIs(d_conv["converged"], True)
            self.assertLess(d_conv["iters_done"], 20)
            sse_lines = sse_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(sse_lines), 1 + d_conv["iters_done"])

            # tol=0.0 with max-iter=1 on real sample reaches max_iter with converged=False.
            proc_max = self.run_cli("seq", [
                "--input", str(SAMPLE_BIN),
                "--variant", "seq",
                "--k", "16",
                "--mode", "tol",
                "--max-iter", "1",
                "--tol=0.0",
                "--json",
            ])
            self.assertEqual(proc_max.returncode, 0, msg=proc_max.stderr)
            d_max = strict_json_loads(proc_max.stdout)
            self.assert_valid_json_payload(
                d_max, "seq", "forgy", False, "tol", 1, 0.0,
                "static", 0, 2000, 18, 16, 1, 42,
            )
            self.assertEqual(d_max["iters_done"], 1)
            self.assertIs(d_max["converged"], False)

            # Default human-readable summary output (no --json).
            proc_txt = self.run_cli("seq", [
                "--input", str(easy_bin),
                "--variant", "seq",
                "--k", "2",
                "--mode", "tol",
                "--max-iter", "10",
            ])
            self.assertEqual(proc_txt.returncode, 0, msg=proc_txt.stderr)
            self.assertIn("variant=seq", proc_txt.stdout)
            self.assertIn("converged=true", proc_txt.stdout)
            self.assertIn("peak_rss_bytes=", proc_txt.stdout)

    def test_n_and_d_slicing_equivalence_and_full_defaults(self) -> None:
        # Verify --n X --d Y on SAMPLE_BIN (2000 x 18) matches a standalone X x Y binary.
        full_vals = rb.BIN_HEADER
        raw = SAMPLE_BIN.read_bytes()
        magic, version, n_full, d_full = full_vals.unpack_from(raw, 0)
        self.assertEqual((magic, version, n_full, d_full), (b"TTSS", 1, 2000, 18))

        sub_n, sub_d = 120, 5
        sliced_vals: list[float] = []
        for row_idx in range(sub_n):
            row_start = full_vals.size + row_idx * d_full * 8
            sliced_vals.extend(struct.unpack_from(f"<{sub_d}d", raw, row_start))

        with tempfile.TemporaryDirectory() as tmp:
            sub_bin = Path(tmp) / "sub.bin"
            write_raw_bin(sub_bin, b"TTSS", 1, sub_n, sub_d, sliced_vals)

            p_sliced = self.run_cli("seq", [
                "--input", str(SAMPLE_BIN), "--variant", "seq", "--k", "4",
                "--n", str(sub_n), "--d", str(sub_d), "--max-iter", "5", "--json",
            ])
            p_standalone = self.run_cli("seq", [
                "--input", str(sub_bin), "--variant", "seq", "--k", "4",
                "--max-iter", "5", "--json",
            ])
            self.assertEqual(p_sliced.returncode, 0)
            self.assertEqual(p_standalone.returncode, 0)
            j_sliced = strict_json_loads(p_sliced.stdout)
            j_standalone = strict_json_loads(p_standalone.stdout)
            self.assertEqual(j_sliced["final_sse"], j_standalone["final_sse"])

        p_n_only = self.run_cli("seq", [
            "--input", str(SAMPLE_BIN), "--variant", "seq", "--k", "4", "--n", "150", "--json",
        ])
        self.assertEqual(strict_json_loads(p_n_only.stdout)["d"], 18)

        p_d_only = self.run_cli("seq", [
            "--input", str(SAMPLE_BIN), "--variant", "seq", "--k", "4", "--d", "4", "--json",
        ])
        self.assertEqual(strict_json_loads(p_d_only.stdout)["n"], 2000)

    def test_exit_code_1_io_and_sse_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            missing_file = self.run_cli("seq", [
                "--input", str(tdir / "does_not_exist.bin"), "--variant", "seq", "--k", "2", "--json",
            ])
            dir_as_input = self.run_cli("seq", [
                "--input", str(tdir), "--variant", "seq", "--k", "2", "--json",
            ])
            bad_sse_parent = self.run_cli("omp", [
                "--input", str(SAMPLE_BIN), "--variant", "omp_thread_local", "--k", "4",
                "--max-iter", "2", "--sse-log", str(tdir / "no_such_dir" / "sse.csv"), "--json",
            ])
            dir_as_sse = self.run_cli("omp", [
                "--input", str(SAMPLE_BIN), "--variant", "omp_thread_local", "--k", "4",
                "--max-iter", "2", "--sse-log", str(tdir), "--json",
            ])
            for proc in (missing_file, dir_as_input, bad_sse_parent, dir_as_sse):
                self.assertEqual(proc.returncode, 1, msg=proc.stderr)
                self.assertEqual(proc.stdout, "")

    def test_exit_code_2_invalid_args_and_target_matrix(self) -> None:
        bad_invocations = [
            ("seq", ["--variant", "seq", "--k", "4"]),
            ("seq", ["--input", str(SAMPLE_BIN), "--k", "4"]),
            ("seq", ["--input", str(SAMPLE_BIN), "--variant", "seq"]),
            ("seq", ["--input", str(SAMPLE_BIN), "--variant", "seq", "--k", "4", "--variant", "seq"]),
            ("seq", ["--input", str(SAMPLE_BIN), "--variant", "seq", "--k", "4", "--json=1"]),
            ("seq", ["--input", str(SAMPLE_BIN), "--variant=", "--k", "4"]),
            ("seq", ["--input", str(SAMPLE_BIN), "--variant", "seq", "--k", "4", "--seed"]),
            ("seq", ["--input", str(SAMPLE_BIN), "--variant", "seq", "--k", "4", "positional"]),
            ("seq", ["--input", str(SAMPLE_BIN), "--variant", "seq", "--k", "4", "--unknown", "1"]),
            ("seq", ["--input", str(SAMPLE_BIN), "--variant", "omp_thread_local", "--k", "4"]),
            ("seq", ["--input", str(SAMPLE_BIN), "--variant", "seq", "--k", "4", "--threads", "2"]),
            ("seq", ["--input", str(SAMPLE_BIN), "--variant", "seq", "--k", "4", "--init", "kmeanspp", "--init-omp", "1"]),
            ("seq_simd", ["--input", str(SAMPLE_BIN), "--variant", "seq_simd", "--k", "4", "--init-omp", "1"]),
            ("seq_simd", ["--input", str(SAMPLE_BIN), "--variant", "seq_simd", "--k", "4", "--threads", "2"]),
            ("seq_simd", ["--input", str(SAMPLE_BIN), "--variant", "seq", "--k", "4"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "seq", "--k", "4"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "mpi", "--k", "4"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "0"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "10", "--n", "5"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "3000"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "4", "--n", "2001"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "4", "--d", "19"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "4", "--max-iter", "0"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "4", "--tol", "-0.1"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "4", "--tol", "nan"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "4", "--tol", "inf"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "4", "--threads", "0"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "4", "--chunk", "-1"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "4", "--init", "random"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "4", "--mode", "auto"]),
            ("omp", ["--input", str(SAMPLE_BIN), "--variant", "omp_critical", "--k", "4", "--schedule", "auto"]),
        ]
        for target, args in bad_invocations:
            proc = self.run_cli(target, args)
            self.assertEqual(proc.returncode, 2, msg=f"expected exit 2 for {target} {args}, got {proc.returncode}: {proc.stderr}")
            self.assertEqual(proc.stdout, "")

    def test_exit_code_3_corrupt_bin_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            short_bin = tdir / "short.bin"
            short_bin.write_bytes(b"TTSS\x01\x00")

            bad_magic = tdir / "bad_magic.bin"
            write_raw_bin(bad_magic, b"XXXX", 1, 2, 2, [0.0, 0.0, 1.0, 1.0])

            bad_ver = tdir / "bad_ver.bin"
            write_raw_bin(bad_ver, b"TTSS", 2, 2, 2, [0.0, 0.0, 1.0, 1.0])

            zero_n = tdir / "zero_n.bin"
            write_raw_bin(zero_n, b"TTSS", 1, 0, 2, [])

            bad_size = tdir / "bad_size.bin"
            write_raw_bin(bad_size, b"TTSS", 1, 3, 2, [0.0, 0.0, 1.0, 1.0])

            oversized = tdir / "trailing.bin"
            write_raw_bin(oversized, b"TTSS", 1, 2, 2, [0.0, 0.0, 1.0, 1.0, 9.0])

            nan_bin = tdir / "nan.bin"
            write_raw_bin(nan_bin, b"TTSS", 1, 2, 2, [0.0, math.nan, 1.0, 1.0])

            inf_bin = tdir / "inf.bin"
            write_raw_bin(inf_bin, b"TTSS", 1, 2, 2, [0.0, math.inf, 1.0, 1.0])

            for p in (short_bin, bad_magic, bad_ver, zero_n, bad_size, oversized, nan_bin, inf_bin):
                proc = self.run_cli("seq", [
                    "--input", str(p), "--variant", "seq", "--k", "2", "--json",
                ])
                self.assertEqual(proc.returncode, 3, msg=f"expected exit 3 for {p.name}, got {proc.returncode}: {proc.stderr}")
                self.assertEqual(proc.stdout, "")

    def test_mpi_cli_json_sse_log_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            sse_path = tdir / "mpi_sse.csv"

            for np_val in (1, 2):
                sse_path.write_text("stale,header,col3,col4\n" + ("1,9999.123456789,10,1.5\n" * 40), encoding="utf-8")
                proc = self.run_mpi_cli(np_val, [
                    f"--input={SAMPLE_BIN}",
                    "--variant=mpi",
                    "--k=8",
                    "--n=400",
                    "--d=6",
                    "--init=forgy",
                    "--init-omp=0",
                    "--mode=fixed_iter",
                    "--max-iter=3",
                    "--tol=1e-6",
                    "--seed=42",
                    f"--threads={np_val}",
                    "--schedule=dynamic",
                    "--chunk=4",
                    f"--sse-log={sse_path}",
                    "--json",
                ])
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                data = strict_json_loads(proc.stdout)
                self.assert_valid_json_payload(
                    data, "mpi", "forgy", False, "fixed_iter", 3, 1e-6,
                    "mpi", 0, 400, 6, 8, np_val, 42, allow_nonzero_comm=True,
                )
                self.assertEqual(data["iters_done"], 3)
                lines = sse_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), 4)
                self.assertAlmostEqual(float(lines[-1].split(",")[1]), float(data["final_sse"]), places=9)

            proc_txt = self.run_mpi_cli(2, [
                "--input", str(SAMPLE_BIN), "--variant", "mpi", "--k", "4", "--max-iter", "2", "--threads", "1",
            ])
            self.assertEqual(proc_txt.returncode, 0, msg=proc_txt.stderr)
            self.assertEqual(proc_txt.stdout.count("variant=mpi"), 1)
            self.assertIn("threads=2", proc_txt.stdout)

            bad_nan = tdir / "mpi_nan.bin"
            write_raw_bin(bad_nan, b"TTSS", 1, 2, 2, [0.0, math.nan, 1.0, 1.0])

            err_cases = [
                (1, ["--input", str(tdir / "missing.bin"), "--variant", "mpi", "--k", "2", "--json"]),
                (1, ["--input", str(SAMPLE_BIN), "--variant", "mpi", "--k", "4", "--max-iter", "1",
                     "--sse-log", str(tdir / "missing_dir" / "sse.csv"), "--json"]),
                (2, ["--input", str(SAMPLE_BIN), "--variant", "seq", "--k", "4"]),
                (2, ["--input", str(SAMPLE_BIN), "--variant", "mpi", "--k", "4", "--init-omp", "1"]),
                (2, ["--input", str(SAMPLE_BIN), "--variant", "mpi", "--k", "4", "--threads", "99"]),
                (2, ["--input", str(SAMPLE_BIN), "--variant", "mpi", "--k", "5000"]),
                (3, ["--input", str(bad_nan), "--variant", "mpi", "--k", "2", "--json"]),
            ]
            for expected_rc, args in err_cases:
                proc = self.run_mpi_cli(2, args)
                self.assertEqual(proc.returncode, expected_rc, msg=f"args={args} stderr={proc.stderr}")
                self.assertEqual(proc.stdout, "")


class RunBenchmarksUnitTest(unittest.TestCase):
    def test_makefile_flags_and_metadata(self) -> None:
        flags = rb.parse_makefile_flags(REPO_ROOT / "Makefile")
        self.assertIn("-fno-tree-vectorize", flags["seq"])
        self.assertIn("-fopenmp-simd", flags["seq_simd"])
        self.assertIn("-fopenmp", flags["omp"])
        self.assertIn("-DTARGET_MPI", flags["mpi"])
        self.assertIn("-D_GLIBCXX_DEBUG", flags["debug"])
        self.assertIn("-fsanitize=address,undefined", flags["asan"])

        env = rb.ensure_runtime_env()
        meta = rb.collect_machine_metadata(REPO_ROOT, "unit_test", env)
        expected_meta_keys = {
            "machine_id", "os", "cpu_model", "physical_cores", "logical_threads",
            "ram_gb", "compiler", "openmp_macro", "flags_by_target",
            "python_version", "git_commit", "captured_at_utc",
        }
        self.assertEqual(set(meta.keys()), expected_meta_keys)
        self.assertGreaterEqual(int(meta["physical_cores"]), 1)
        self.assertGreaterEqual(int(meta["logical_threads"]), int(meta["physical_cores"]))

    def test_hardware_probe_cross_platform_and_fallbacks(self) -> None:
        # Windows single-socket dict CIM output.
        win_ok = subprocess.CompletedProcess(
            ["powershell"], 0,
            stdout=json.dumps({"procs": {"Name": "Mock i5", "NumberOfCores": 8, "NumberOfLogicalProcessors": 12}, "ram": 16 * (1024 ** 3)}),
            stderr="",
        )
        with mock.patch.object(rb.sys, "platform", "win32"), mock.patch.object(rb.subprocess, "run", return_value=win_ok):
            cpu, phys, logi, ram = rb.probe_hardware()
            self.assertEqual((cpu, phys, logi, ram), ("Mock i5", 8, 12, 16.0))

        with mock.patch.object(rb.sys, "platform", "win32"), mock.patch.object(rb.subprocess, "run", side_effect=OSError("no ps")):
            _, phys_fb, logi_fb, ram_fb = rb.probe_hardware()
            self.assertGreaterEqual(logi_fb, 1)
            self.assertEqual(phys_fb, logi_fb)
            self.assertEqual(ram_fb, 0.0)

        # Linux /proc/cpuinfo (EOF without trailing blank line) & /proc/meminfo parsing.
        cpuinfo_txt = "\n".join([
            "processor\t: 0", "model name\t: Mock Xeon", "physical id\t: 0", "core id\t: 0", "",
            "processor\t: 1", "model name\t: Mock Xeon", "physical id\t: 0", "core id\t: 0", "",
            "processor\t: 2", "model name\t: Mock Xeon", "physical id\t: 0", "core id\t: 1",
        ])
        meminfo_txt = "MemTotal:       16777216 kB\nMemFree:        1000 kB\n"

        real_is_file = Path.is_file
        real_read_text = Path.read_text

        def fake_is_file(self_path: Path) -> bool:
            if str(self_path).replace("\\", "/") in ("/proc/cpuinfo", "/proc/meminfo"):
                return True
            return real_is_file(self_path)

        def fake_read_text(self_path: Path, *args, **kwargs) -> str:
            norm = str(self_path).replace("\\", "/")
            if norm == "/proc/cpuinfo":
                return cpuinfo_txt
            if norm == "/proc/meminfo":
                return meminfo_txt
            return real_read_text(self_path, *args, **kwargs)

        with mock.patch.object(rb.sys, "platform", "linux"), \
             mock.patch.object(rb.platform, "processor", return_value=""), \
             mock.patch.object(Path, "is_file", fake_is_file), \
             mock.patch.object(Path, "read_text", fake_read_text):
            cpu_l, phys_l, _, ram_l = rb.probe_hardware()
            self.assertEqual(cpu_l, "Mock Xeon")
            self.assertEqual(phys_l, 2)
            self.assertEqual(ram_l, 16.0)

        # Git dirty suffix & fallback.
        clean_res = subprocess.CompletedProcess([], 0, stdout="abc1234\n", stderr="")
        dirty_res = subprocess.CompletedProcess([], 0, stdout=" M foo.cpp\n", stderr="")
        with mock.patch.object(rb.subprocess, "run", side_effect=[clean_res, dirty_res]):
            self.assertEqual(rb.probe_git_commit(REPO_ROOT), "abc1234-dirty")
        with mock.patch.object(rb.subprocess, "run", side_effect=OSError("no git")):
            self.assertEqual(rb.probe_git_commit(REPO_ROOT), "unknown")

    def test_child_env_and_windows_msys2_path(self) -> None:
        clean_base = {
            "PATH": os.environ.get("PATH", ""),
            "OMP_THREAD_LIMIT": "2",
            "OMP_DYNAMIC": "TRUE",
            "OMP_WAIT_POLICY": "PASSIVE",
            "OMP_MAX_ACTIVE_LEVELS": "1",
            "OMP_PROC_BIND": "spread",
            "OMP_PLACES": "threads",
            "OMP_NUM_THREADS": "3",
            "OMP_SCHEDULE": "guided",
        }
        env_omp, b_omp, p_omp = rb.build_child_env("omp_thread_local", "pin", clean_base)
        self.assertEqual((b_omp, p_omp), ("close", "cores"))
        for stale in ("OMP_THREAD_LIMIT", "OMP_DYNAMIC", "OMP_WAIT_POLICY", "OMP_MAX_ACTIVE_LEVELS", "OMP_NUM_THREADS", "OMP_SCHEDULE"):
            self.assertNotIn(stale, env_omp)

        env_inh, b_inh, p_inh = rb.build_child_env("omp_thread_local", "inherit", clean_base)
        self.assertEqual((b_inh, p_inh), ("spread", "threads"))
        self.assertEqual(env_inh.get("OMP_THREAD_LIMIT"), "2")

        env_seq, b_seq, p_seq = rb.build_child_env("seq", "pin", clean_base)
        self.assertEqual((b_seq, p_seq), ("unset", "unset"))
        for stale in ("OMP_THREAD_LIMIT", "OMP_PROC_BIND", "OMP_PLACES", "OMP_NUM_THREADS", "OMP_SCHEDULE"):
            self.assertNotIn(stale, env_seq)

        _, b_mpi, p_mpi = rb.build_child_env("mpi", "pin", clean_base)
        self.assertEqual((b_mpi, p_mpi), ("mpi", "mpi"))

        with mock.patch.object(rb.sys, "platform", "win32"), \
             mock.patch.object(rb.os, "pathsep", ";"), \
             mock.patch.object(rb.os.path, "normcase", str.lower), \
             mock.patch.object(Path, "is_dir", return_value=True):
            msys_str = str(rb.MSYS2_UCRT64_BIN)
            env = rb.ensure_runtime_env({"PATH": ";".join([r"C:\Windows", msys_str])})
            parts = env["PATH"].split(";")
            self.assertEqual(parts[0], msys_str)
            self.assertEqual(parts.count(msys_str), 1)

        with mock.patch.object(rb.sys, "platform", "linux"):
            env_linux = rb.ensure_runtime_env({"PATH": "/usr/bin:/bin"})
            self.assertEqual(env_linux["PATH"], "/usr/bin:/bin")

    def test_build_experiments_cli_commands_and_prerequisites(self) -> None:
        smoke = rb.build_experiments(["smoke_n100k"], p_opt=8, threads_list=[1, 2, 4, 8, 12])
        self.assertEqual(len(smoke), 9)
        self.assertTrue(all(c.log_sse for c in smoke))
        self.assertEqual({c.variant for c in smoke}, {
            "seq", "seq_simd", "omp_critical", "omp_atomic", "omp_thread_local", "omp_fused_padded_simd",
        })

        e05 = rb.build_experiments(["E05"], p_opt=8, threads_list=[1, 2, 4, 8, 12])
        self.assertEqual(len(e05), 12)  # seq + seq_simd + 2 omp * 5 threads
        self.assertTrue(all(not c.log_sse for c in e05))

        e07 = rb.build_experiments(["E07"], p_opt=8, threads_list=[8], e07_max_iter=5)
        self.assertEqual(len(e07), 5)
        self.assertTrue(all(c.max_iter == 5 for c in e07))

        e08 = rb.build_experiments(["E08"], p_opt=8, threads_list=[8])
        self.assertEqual(len(e08), 14)  # 2 datasets * (seq + 2 omp * 3 schedules)
        self.assertEqual({(c.schedule, c.chunk) for c in e08}, {("static", 0), ("dynamic", 1024), ("guided", 1024)})

        t25 = rb.build_experiments(["E09", "E10", "E11", "E12", "E13", "E16"], p_opt=12, threads_list=[12])
        self.assertEqual(len(t25), 49)  # E09(4)+E10(4)+E11(4)+E12(16)+E13(12)+E16(9)
        self.assertEqual([c.input_path for c in t25 if c.exp_id == "E12"][::4], [
            "data/processed/susy_n1000000_d4.bin",
            "data/processed/susy_n1000000_d8.bin",
            "data/processed/susy_n1000000_d12.bin",
            "data/processed/susy_n1000000_d18.bin",
        ])
        self.assertEqual(sorted({c.k for c in t25 if c.exp_id == "E13"}), [8, 32, 128])
        self.assertEqual({c.variant for c in t25 if c.exp_id == "E16"}, {
            "seq", "omp_thread_local", "omp_fused_padded_simd",
        })
        self.assertTrue(all(
            c.threads == (1 if c.variant in ("seq", "seq_simd") else 12) for c in t25
        ))

        e14 = rb.build_experiments(["E14"], p_opt=8, threads_list=[8])
        self.assertEqual(len(e14), 12)
        self.assertEqual({c.k for c in e14}, {32, 128})
        self.assertEqual({c.init_parallel for c in e14}, {False, True})

        e15 = rb.build_experiments(["E15"], p_opt=8, threads_list=[8], e15_seeds=[11, 22])
        self.assertEqual(len(e15), 8)
        self.assertTrue(all(c.mode == "tol" and c.max_iter == 100 and c.log_sse for c in e15))

        a1 = rb.build_experiments(rb.A1_EXPERIMENTS, p_opt=8, threads_list=[1, 4, 8])
        self.assertTrue(all(c.problem == "A1-Dot" for c in a1))

        e18 = rb.build_experiments(["E18"], p_opt=8, threads_list=[8])
        self.assertEqual(sum(1 for c in e18 if c.variant == "mpi"), 8)

        with mock.patch.object(rb, "find_mpiexec", return_value="mpiexec"):
            cmd_mpi = rb.build_cli_command(REPO_ROOT, [c for c in e18 if c.variant == "mpi"][0], {})
            self.assertEqual(cmd_mpi[:3], ["mpiexec", "-n", "1"])

        with self.assertRaises(FileNotFoundError):
            rb.validate_prerequisites(REPO_ROOT, [rb.BenchCase(
                problem="A2-KMeans", exp_id="E05", variant="seq", input_path="data/processed/nonexistent_999.bin",
            )], {})

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "results"
            missing_case = rb.BenchCase(
                problem="A2-KMeans", exp_id="E09", variant="seq",
                input_path=str(Path(tmp) / "missing_input.bin"), threads=1,
            )
            with mock.patch.object(rb, "build_experiments", return_value=[missing_case]):
                rc_err = rb.main([
                    "--machine-id", "box", "--exp", "E09", "--p-opt", "12", "--out-dir", str(out_dir),
                ])
            self.assertEqual(rc_err, 1)
            self.assertFalse((out_dir / "raw" / "machine_box.json").exists())

    def test_rel_sse_diff_seq_eligibility_and_fallback(self) -> None:
        rows = [
            # Warmup seq only (seed=1): warmup used as fallback.
            {"exp_id": "E05", "dataset": "ds", "n": "100", "d": "4", "k": "8",
             "init_method": "forgy", "init_parallel": "0", "seed": "1",
             "mode": "fixed_iter", "variant": "seq", "is_warmup": "1",
             "status": "OK", "final_sse": "0.5", "rel_sse_diff_seq": ""},
            {"exp_id": "E05", "dataset": "ds", "n": "100", "d": "4", "k": "8",
             "init_method": "forgy", "init_parallel": "0", "seed": "1",
             "mode": "fixed_iter", "variant": "omp_thread_local", "is_warmup": "0",
             "status": "OK", "final_sse": "0.6", "rel_sse_diff_seq": ""},
            # Measured seq overrides warmup (seed=42).
            {"exp_id": "E05", "dataset": "ds", "n": "100", "d": "4", "k": "8",
             "init_method": "forgy", "init_parallel": "0", "seed": "42",
             "mode": "fixed_iter", "variant": "seq", "is_warmup": "1",
             "status": "OK", "final_sse": "999.0", "rel_sse_diff_seq": ""},
            {"exp_id": "E05", "dataset": "ds", "n": "100", "d": "4", "k": "8",
             "init_method": "forgy", "init_parallel": "0", "seed": "42",
             "mode": "fixed_iter", "variant": "seq", "is_warmup": "0",
             "status": "OK", "final_sse": "200.0", "rel_sse_diff_seq": ""},
            {"exp_id": "E05", "dataset": "ds", "n": "100", "d": "4", "k": "8",
             "init_method": "forgy", "init_parallel": "0", "seed": "42",
             "mode": "fixed_iter", "variant": "omp_thread_local", "is_warmup": "0",
             "status": "OK", "final_sse": "200.0002", "rel_sse_diff_seq": ""},
            # Ineligible rows -> blank.
            {"exp_id": "E05", "dataset": "ds", "n": "100", "d": "4", "k": "8",
             "init_method": "forgy", "init_parallel": "1", "seed": "42",
             "mode": "fixed_iter", "variant": "omp_thread_local", "is_warmup": "0",
             "status": "OK", "final_sse": "195.0", "rel_sse_diff_seq": ""},
            {"exp_id": "E05", "dataset": "ds", "n": "100", "d": "4", "k": "8",
             "init_method": "forgy", "init_parallel": "0", "seed": "99",
             "mode": "fixed_iter", "variant": "omp_thread_local", "is_warmup": "0",
             "status": "OK", "final_sse": "200.0", "rel_sse_diff_seq": ""},
            {"exp_id": "E15", "dataset": "ds", "n": "100", "d": "4", "k": "8",
             "init_method": "forgy", "init_parallel": "0", "seed": "42",
             "mode": "tol", "variant": "omp_fused_padded_simd", "is_warmup": "0",
             "status": "OK", "final_sse": "199.0", "rel_sse_diff_seq": ""},
        ]
        rb.compute_rel_sse_diff_seq(rows)
        self.assertAlmostEqual(float(rows[1]["rel_sse_diff_seq"]), 0.1, places=12)  # max(1.0, 0.5) == 1.0
        self.assertAlmostEqual(float(rows[4]["rel_sse_diff_seq"]), 1e-6, places=12)
        self.assertEqual(rows[5]["rel_sse_diff_seq"], "")
        self.assertEqual(rows[6]["rel_sse_diff_seq"], "")
        self.assertEqual(rows[7]["rel_sse_diff_seq"], "")

    def test_make_a2_row_timeout_preserves_n_d_and_merges_partial_timeout(self) -> None:
        case = rb.BenchCase(problem="A2-KMeans", exp_id="E07", variant="omp_critical", limit_n=0, limit_d=0, k=32, threads=8)
        ok_payload = {
            "n": 1000000, "d": 12, "threads": 8, "iters_done": 20, "converged": False,
            "t_io_ms": 5.0, "t_init_ms": 1.0, "t_assign_ms": 100.0, "t_update_ms": 200.0,
            "t_comm_ms": 0.0, "t_compute_ms": 300.0, "t_total_ms": 306.0,
            "ms_per_iter": 15.0, "final_sse": 900.0, "peak_rss_bytes": 104857600,
        }
        r1 = rb.make_a2_row(case, "m1", "ds", "sha", "close", "cores", 1, 0, "OK", ok_payload, "abc", "g++", "-O3", "ts", eff_n=1000000, eff_d=12)
        r2 = rb.make_a2_row(case, "m1", "ds", "sha", "close", "cores", 2, 0, "TIMEOUT", ok_payload, "abc", "g++", "-O3", "ts", eff_n=1000000, eff_d=12)
        self.assertEqual((r2["n"], r2["d"]), ("1000000", "12"))
        for col in rb.A2_METRIC_CLEAR_COLS:
            self.assertEqual(r2[col], "", msg=f"{col} must be blank on TIMEOUT")

        summary = rb.build_a2_summary([r1, r2])
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["status"], "PARTIAL_TIMEOUT")
        self.assertEqual(summary[0]["num_runs"], "1")
        for col in ("t_compute_median_ms", "cost_median", "peak_rss_max_mib", "speedup_vs_seq_median"):
            self.assertEqual(summary[0][col], "")

    def test_a1_and_a2_summaries_statuses_and_columns(self) -> None:
        a1_rows = []
        base1 = rb.BenchCase(problem="A1-Dot", exp_id="E01", variant="seq", n=1000000, threads=1, reps=10)
        for idx, tc in ((0, 999.0), (1, 10.0), (2, 12.0)):
            p = {"n": 1000000, "threads": 1, "t_io_ms": 0.0, "t_init_ms": 1.0, "t_compute_ms": tc,
                 "t_total_ms": 1.0 + tc, "bandwidth_gbps": 16.0, "value": 1.0, "ref_value": 1.0,
                 "rel_error": 0.0, "peak_rss_bytes": 2097152}
            a1_rows.append(rb.make_a1_row(base1, "m1", "unset", "unset", idx, 1 if idx == 0 else 0, "OK", p, "abc", "g++", "-O3", "ts"))

        c_simd = rb.BenchCase(problem="A1-Dot", exp_id="E01", variant="seq_simd", n=1000000, threads=1, reps=10)
        p_simd = {"n": 1000000, "threads": 1, "t_io_ms": 0.0, "t_init_ms": 1.0, "t_compute_ms": 5.0,
                  "t_total_ms": 6.0, "bandwidth_gbps": 32.0, "value": 1.0, "ref_value": 1.0,
                  "rel_error": 0.0, "peak_rss_bytes": 2097152}
        a1_rows.append(rb.make_a1_row(c_simd, "m1", "unset", "unset", 1, 0, "OK", p_simd, "abc", "g++", "-O3", "ts"))

        c_omp = rb.BenchCase(problem="A1-Dot", exp_id="E01", variant="omp_reduction", n=1000000, threads=4, reps=10)
        for idx, tc in ((1, 2.0), (2, 4.0)):
            p_omp = {"n": 1000000, "threads": 4, "t_io_ms": 0.0, "t_init_ms": 1.0, "t_compute_ms": tc,
                     "t_total_ms": 1.0 + tc, "bandwidth_gbps": 50.0, "value": 1.0, "ref_value": 1.0,
                     "rel_error": 0.0, "peak_rss_bytes": 4194304}
            a1_rows.append(rb.make_a1_row(c_omp, "m1", "close", "cores", idx, 0, "OK", p_omp, "abc", "g++", "-O3", "ts"))

        c_to = rb.BenchCase(problem="A1-Dot", exp_id="E01", variant="omp_false_sharing", n=1000000, threads=4, reps=10)
        a1_rows.append(rb.make_a1_row(c_to, "m1", "close", "cores", 1, 0, "TIMEOUT", None, "abc", "g++", "-O3", "ts"))

        c_err = rb.BenchCase(problem="A1-Dot", exp_id="E01", variant="omp_padded", n=1000000, threads=4, reps=10)
        a1_rows.append(rb.make_a1_row(c_err, "m1", "close", "cores", 1, 0, "OK", p_omp, "abc", "g++", "-O3", "ts"))
        a1_rows.append(rb.make_a1_row(c_err, "m1", "close", "cores", 2, 0, "ERROR_1", None, "abc", "g++", "-O3", "ts"))

        a1_sum = {r["variant"]: r for r in rb.build_a1_summary(a1_rows)}
        self.assertEqual(list(a1_sum["omp_reduction"].keys()), rb.A1_SUMMARY_COLUMNS)
        self.assertAlmostEqual(float(a1_sum["seq"]["t_compute_median_ms"]), 11.0)
        self.assertAlmostEqual(float(a1_sum["omp_reduction"]["t_compute_median_ms"]), 3.0)
        self.assertAlmostEqual(float(a1_sum["omp_reduction"]["speedup_vs_seq_median"]), 11.0 / 3.0)
        self.assertAlmostEqual(float(a1_sum["omp_reduction"]["speedup_vs_seq_simd_median"]), 5.0 / 3.0)
        self.assertAlmostEqual(float(a1_sum["omp_reduction"]["efficiency_vs_seq_median"]), (11.0 / 3.0) / 4.0)
        self.assertAlmostEqual(float(a1_sum["omp_reduction"]["cost_median"]), 12.0)
        self.assertAlmostEqual(float(a1_sum["omp_reduction"]["peak_rss_max_mib"]), 4.0)
        self.assertEqual(a1_sum["omp_false_sharing"]["status"], "TIMEOUT")
        self.assertEqual(a1_sum["omp_false_sharing"]["num_runs"], "0")
        self.assertEqual(a1_sum["omp_padded"]["status"], "PARTIAL_ERROR")
        self.assertEqual(a1_sum["omp_padded"]["t_compute_median_ms"], "")

    def test_a1_pinned_preflight_requires_effective_core_masks(self) -> None:
        case = rb.BenchCase(problem="A1-Dot", exp_id="E04", variant="omp_false_sharing", threads=8)
        args = rb.parse_args([])
        payload = {
            "problem": "A1-Dot", "variant": case.variant, "n": 1, "threads": 2,
            "schedule": "static", "chunk": 0, "reps": 1, "t_io_ms": 0.0, "t_init_ms": 0.0,
            "t_compute_ms": 0.0, "t_total_ms": 0.0, "bandwidth_gbps": 0.0,
            "value": 0.503, "ref_value": 0.503, "rel_error": 0.0, "peak_rss_bytes": 1024,
        }
        report = "  [host] OMP_PROC_BIND = 'CLOSE'\n  [host] OMP_PLACES = '{0,4},{1,5}'\n"
        masks = "TTSS_A1_AFFINITY 0 0,4\nTTSS_A1_AFFINITY 1 1,5\n"
        with mock.patch.object(rb.subprocess, "run", return_value=subprocess.CompletedProcess(
            [], 0, stdout=json.dumps(payload), stderr=report + masks,
        )) as run:
            rb.verify_a1_openmp_affinity(REPO_ROOT, [case], {}, args)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--n") + 1], "1")
        self.assertEqual(cmd[cmd.index("--threads") + 1], "2")
        self.assertEqual(run.call_args.kwargs["env"]["OMP_PLACES"], "cores")

        for stderr in (
            "libgomp: Affinity not supported on this configuration\n",
            report.replace("{0,4},{1,5}", "") + masks,
            report + masks.replace("1 1,5", "1 0,4"),
        ):
            with self.subTest(stderr=stderr), mock.patch.object(
                rb.subprocess, "run",
                return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr=stderr),
            ):
                with self.assertRaisesRegex(RuntimeError, "ERROR_AFFINITY"):
                    rb.verify_a1_openmp_affinity(REPO_ROOT, [case], {}, args)

        with mock.patch.object(rb.subprocess, "run") as run:
            rb.verify_a1_openmp_affinity(
                REPO_ROOT, [case], {"OMP_PROC_BIND": "false"}, rb.parse_args(["--omp-env", "inherit"]),
            )
        run.assert_not_called()

    def test_a1_rejects_invalid_accuracy_before_recording_results(self) -> None:
        payload = {
            "problem": "A1-Dot", "variant": "seq", "n": 20_000_000,
            "threads": 1, "schedule": "static", "chunk": 0, "reps": 1,
            "t_io_ms": 0.0, "t_init_ms": 1.0, "t_compute_ms": 2.0, "t_total_ms": 3.0,
            "bandwidth_gbps": 16.0, "value": 1.0, "ref_value": 1.0,
            "rel_error": 0.0, "peak_rss_bytes": 1024,
        }
        for error_json, expected in (
            ("0", "OK"), ("9.999e-12", "OK"), ("1e-11", "ERROR_ACCURACY"),
            ("1.2569984798567536e-11", "ERROR_ACCURACY"), ("-1e-12", "ERROR_ACCURACY"),
            ("NaN", "ERROR_JSON"), ("1e400", "ERROR_SCHEMA"),
            ('"0.0"', "ERROR_SCHEMA"), ("false", "ERROR_SCHEMA"),
        ):
            with self.subTest(rel_error=error_json):
                stdout = json.dumps(payload).replace('"rel_error": 0.0', f'"rel_error": {error_json}')
                cli_result = subprocess.CompletedProcess(["dot_cli"], 0, stdout=stdout, stderr="")
                with mock.patch.object(rb.subprocess, "run", return_value=cli_result):
                    status, data, _ = rb.run_single_invocation(["dot_cli"], {}, "A1-Dot", 1.0, REPO_ROOT)
                self.assertEqual(status, expected)
                case = rb.BenchCase(problem="A1-Dot", exp_id="E03", variant="seq", n=20_000_000)
                row = rb.make_a1_row(case, "m1", "unset", "unset", 1, 0, status, data, "abc", "g++", "-O3", "ts")
                if expected == "OK":
                    self.assertIsNotNone(data)
                    self.assertNotEqual(row["t_compute_ms"], "")
                else:
                    self.assertIsNone(data)
                    self.assertEqual(row["t_compute_ms"], "")
                    self.assertEqual(row["rel_error"], "")

        args = rb.parse_args(["--warmup", "0", "--runs", "1"])
        for verify, n, expected in ((1, 20_000_000, "OK"), (1, 1, "ERROR_SCHEMA"), (0, 20_000_000, "ERROR_ACCURACY")):
            with self.subTest(verify=verify, returned_n=n):
                case = rb.BenchCase(problem="A1-Dot", exp_id="E03", variant="seq", n=20_000_000, verify=verify)
                stdout = json.dumps({**payload, "n": n})
                cli_result = subprocess.CompletedProcess(["dot_cli"], 0, stdout=stdout, stderr="")
                rows = []
                with mock.patch.object(rb.subprocess, "run", return_value=cli_result):
                    errors, _ = rb._run_case_batch(
                        [case], REPO_ROOT, "m1", args, {}, {}, "abc", "g++",
                        REPO_ROOT, REPO_ROOT, "test", {}, set(), rows, [],
                    )
                self.assertEqual(errors, int(expected != "OK"))
                self.assertEqual(rows[0]["status"], expected)
                self.assertEqual(rows[0]["n"], "20000000")

    def test_a1_summary_excludes_previously_accepted_invalid_baseline(self) -> None:
        payload = {
            "n": 20_000_000, "threads": 1, "t_io_ms": 0.0, "t_init_ms": 1.0,
            "t_compute_ms": 2.0, "t_total_ms": 3.0, "bandwidth_gbps": 16.0,
            "value": 1.0, "ref_value": 1.0, "rel_error": 1e-11, "peak_rss_bytes": 1024,
        }
        case = rb.BenchCase(problem="A1-Dot", exp_id="E03", variant="seq", n=20_000_000)
        seq = rb.make_a1_row(case, "m1", "unset", "unset", 1, 0, "OK", payload, "abc", "g++", "-O3", "ts")
        parallel = {**seq, "variant": "omp_reduction", "threads": "8", "rel_error": "1e-15"}
        by_variant = {r["variant"]: r for r in rb.build_a1_summary([seq, parallel])}
        self.assertEqual(by_variant["seq"]["status"], "ERROR")
        self.assertEqual(by_variant["seq"]["num_runs"], "0")
        self.assertEqual(by_variant["omp_reduction"]["speedup_vs_seq_median"], "")

    def test_run_single_invocation_mocked_and_real_timeout(self) -> None:
        with mock.patch.object(rb.subprocess, "run", side_effect=subprocess.TimeoutExpired(["x"], 0.1)):
            st, pl, _ = rb.run_single_invocation(["x"], {}, "A2-KMeans", 0.1, REPO_ROOT)
            self.assertEqual((st, pl), ("TIMEOUT", None))

        bad_rc = subprocess.CompletedProcess(["x"], 2, stdout="", stderr="bad arg")
        with mock.patch.object(rb.subprocess, "run", return_value=bad_rc):
            st, pl, diag = rb.run_single_invocation(["x"], {}, "A2-KMeans", 1.0, REPO_ROOT)
            self.assertEqual((st, pl, diag), ("ERROR_2", None, "bad arg"))

        bad_json = subprocess.CompletedProcess(["x"], 0, stdout="{not json", stderr="")
        with mock.patch.object(rb.subprocess, "run", return_value=bad_json):
            st, pl, _ = rb.run_single_invocation(["x"], {}, "A2-KMeans", 1.0, REPO_ROOT)
            self.assertEqual((st, pl), ("ERROR_JSON", None))

        bad_schema = subprocess.CompletedProcess(["x"], 0, stdout=json.dumps({"problem": "A2-KMeans", "n": 10}), stderr="")
        with mock.patch.object(rb.subprocess, "run", return_value=bad_schema):
            st, pl, _ = rb.run_single_invocation(["x"], {}, "A2-KMeans", 1.0, REPO_ROOT)
            self.assertEqual((st, pl), ("ERROR_SCHEMA", None))

        cmd = [sys.executable, "-c", "import threading; threading.Event().wait(5.0)"]
        st_real, pl_real, _ = rb.run_single_invocation(cmd, rb.ensure_runtime_env(), "A2-KMeans", 0.25, REPO_ROOT)
        self.assertEqual((st_real, pl_real), ("TIMEOUT", None))

        self.assertFalse(rb.parse_args([]).win_high_priority)
        self.assertTrue(rb.parse_args(["--win-high-priority"]).win_high_priority)
        self.assertEqual(rb.resolve_win_creationflags(False), 0)
        with mock.patch.object(rb.sys, "platform", "linux"):
            self.assertEqual(rb.resolve_win_creationflags(True), 0)
        with mock.patch.object(rb.sys, "platform", "win32"), \
             mock.patch.object(rb.subprocess, "HIGH_PRIORITY_CLASS", 0x80, create=True):
            self.assertEqual(rb.resolve_win_creationflags(True), 0x80)

        with mock.patch.object(rb.sys, "platform", "win32"), \
             mock.patch.object(rb.subprocess, "run", return_value=bad_rc) as mocked_run:
            rb.run_single_invocation(["x"], {}, "A2-KMeans", 1.0, REPO_ROOT, creationflags=0x80)
            self.assertEqual(mocked_run.call_args.kwargs.get("creationflags"), 0x80)
        with mock.patch.object(rb.sys, "platform", "linux"), \
             mock.patch.object(rb.subprocess, "run", return_value=bad_rc) as mocked_run_linux:
            rb.run_single_invocation(["x"], {}, "A2-KMeans", 1.0, REPO_ROOT, creationflags=0x80)
            self.assertNotIn("creationflags", mocked_run_linux.call_args.kwargs)
        with mock.patch.object(rb.subprocess, "run", return_value=bad_rc) as mocked_run_default:
            rb.run_single_invocation(["x"], {}, "A2-KMeans", 1.0, REPO_ROOT)
            self.assertNotIn("creationflags", mocked_run_default.call_args.kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "results"
            e09_case = rb.BenchCase(
                problem="A2-KMeans", exp_id="E09", variant="seq", input_path=str(SAMPLE_BIN), threads=1,
            )
            seen_flags = []

            def spy_invoke(cmd, env, expected_problem, timeout_sec, cwd, creationflags=0):
                seen_flags.append(creationflags)
                return "TIMEOUT", None, "to"

            with mock.patch.object(rb, "build_experiments", return_value=[e09_case]), \
                 mock.patch.object(rb, "resolve_win_creationflags", side_effect=lambda flag: 0x80 if flag else 0) as mocked_flags, \
                 mock.patch.object(rb, "run_single_invocation", side_effect=spy_invoke):
                rc_hp = rb.main([
                    "--machine-id", "box", "--exp", "E09", "--p-opt", "12",
                    "--runs", "1", "--warmup", "0", "--win-high-priority",
                    "--out-dir", str(out_dir),
                ])
            self.assertEqual(rc_hp, 0)
            mocked_flags.assert_called_with(True)
            self.assertEqual(seen_flags, [0x80])

    def test_allocate_sse_path_disambiguation_and_append(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            used: set = set()
            c1 = rb.BenchCase(problem="A2-KMeans", exp_id="E08", variant="omp_thread_local", schedule="static", chunk=0, threads=8, seed=42)
            c2 = rb.BenchCase(problem="A2-KMeans", exp_id="E08", variant="omp_thread_local", schedule="dynamic", chunk=1024, threads=8, seed=42)
            p1 = rb.allocate_sse_path(tdir, c1, "ds", 8, 1, used)
            p2 = rb.allocate_sse_path(tdir, c2, "ds", 8, 1, used)
            p3 = rb.allocate_sse_path(tdir, c2, "ds", 8, 1, used)
            self.assertEqual(p1.name, "E08_ds_omp_thread_local_forgy_p8_s42_r1.csv")
            self.assertEqual(p2.name, "E08_ds_omp_thread_local_forgy_p8_s42_r1_k32_dynamic1024_ip0.csv")
            self.assertEqual(p3.name, "E08_ds_omp_thread_local_forgy_p8_s42_r1_k32_dynamic1024_ip0_2.csv")

            # Test --append preservation vs replacement.
            csv_path = tdir / "a2_kmeans_runs.csv"
            rb.write_csv_rows(csv_path, ["exp_id", "val"], [
                {"exp_id": "KEEP_ME", "val": "1"},
                {"exp_id": "REPLACE_ME", "val": "old"},
            ])
            kept = rb.read_existing_csv(csv_path, {"REPLACE_ME"})
            self.assertEqual(kept, [{"exp_id": "KEEP_ME", "val": "1"}])

    def test_harness_end_to_end_append_and_exit_codes(self) -> None:
        if not cli_exe("seq").is_file() or not cli_exe("omp").is_file():
            self.skipTest("Built binaries missing for end-to-end harness test")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "results"
            case_seq = rb.BenchCase(
                problem="A2-KMeans", exp_id="E09", variant="seq", input_path=str(SAMPLE_BIN),
                k=8, init_method="forgy", init_parallel=False, mode="fixed_iter", max_iter=3,
                threads=1, seed=42, log_sse=True,
            )
            case_omp = rb.BenchCase(
                problem="A2-KMeans", exp_id="E10", variant="omp_thread_local", input_path=str(SAMPLE_BIN),
                k=8, init_method="forgy", init_parallel=False, mode="fixed_iter", max_iter=3,
                threads=2, seed=42, log_sse=True,
            )

            with mock.patch.object(rb, "build_experiments", return_value=[case_seq]):
                self.assertEqual(rb.main(["--machine-id", "box", "--exp", "E09", "--out-dir", str(out_dir), "--runs", "1", "--warmup", "1", "--p-opt", "2"]), 0)
            with mock.patch.object(rb, "build_experiments", return_value=[case_omp]):
                self.assertEqual(rb.main(["--machine-id", "box", "--exp", "E10", "--out-dir", str(out_dir), "--runs", "1", "--warmup", "1", "--p-opt", "2", "--append"]), 0)

            with (out_dir / "raw" / "a2_kmeans_runs.csv").open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, rb.A2_RAW_COLUMNS)
                rows = list(reader)
            self.assertEqual([r["exp_id"] for r in rows], ["E09", "E09", "E10", "E10"])

            # TIMEOUT-only returns 0; ERROR returns 1.
            with mock.patch.object(rb, "build_experiments", return_value=[case_seq]), \
                 mock.patch.object(rb, "run_single_invocation", return_value=("TIMEOUT", None, "to")):
                self.assertEqual(rb.main(["--machine-id", "box", "--exp", "E09", "--out-dir", str(out_dir), "--runs", "1", "--warmup", "0", "--p-opt", "2"]), 0)

            with mock.patch.object(rb, "build_experiments", return_value=[case_seq]), \
                 mock.patch.object(rb, "run_single_invocation", return_value=("ERROR_2", None, "err")):
                self.assertEqual(rb.main(["--machine-id", "box", "--exp", "E09", "--out-dir", str(out_dir), "--runs", "1", "--warmup", "0", "--p-opt", "2"]), 1)

    def test_select_p_opt_from_e05_threshold_and_fallback(self) -> None:
        def make_e05(threads: int, tc: float) -> dict:
            return {
                "exp_id": "E05", "machine_id": "m", "dataset": "ds", "variant": "omp_fused_padded_simd",
                "init_method": "forgy", "init_parallel": "0", "mode": "fixed_iter", "max_iter": "20",
                "tol": "1e-6", "schedule": "static", "chunk": "0", "n": "1000", "d": "12", "k": "32",
                "threads": str(threads), "is_warmup": "0", "status": "OK",
                "t_io_ms": "1", "t_init_ms": "1", "t_assign_ms": "1", "t_update_ms": "1",
                "t_comm_ms": "0", "t_compute_ms": str(tc), "ms_per_iter": str(tc / 20.0),
                "iters_done": "20", "final_sse": "10", "peak_rss_bytes": "1048576",
            }

        # < 3% improvement from p=12 -> prefer physical_cores (8).
        self.assertEqual(rb.select_p_opt_from_e05([make_e05(8, 100.0), make_e05(12, 98.5)], 8), 8)
        # >= 3% improvement from p=12 -> pick 12.
        self.assertEqual(rb.select_p_opt_from_e05([make_e05(8, 100.0), make_e05(12, 95.0)], 8), 12)
        # < 3% gap check ignores non-better candidates; p=4 much faster -> pick 4.
        self.assertEqual(rb.select_p_opt_from_e05([make_e05(4, 80.0), make_e05(8, 100.0)], 8), 4)
        # No candidates -> fallback physical_cores.
        self.assertEqual(rb.select_p_opt_from_e05([], 8), 8)

    def test_auto_p_opt_early_timeout_abort_and_e07_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "results"
            e05_cases = [
                rb.BenchCase(problem="A2-KMeans", exp_id="E05", variant="seq", input_path=str(SAMPLE_BIN), max_iter=20, threads=1),
                rb.BenchCase(problem="A2-KMeans", exp_id="E05", variant="omp_fused_padded_simd", input_path=str(SAMPLE_BIN), max_iter=20, threads=4),
                rb.BenchCase(problem="A2-KMeans", exp_id="E05", variant="omp_fused_padded_simd", input_path=str(SAMPLE_BIN), max_iter=20, threads=8),
            ]
            call_log: list = []

            def fake_build(exp_ids, p_opt, threads_list, e07_max_iter=20):
                if exp_ids == ["E05"]:
                    return e05_cases
                out = []
                for eid in exp_ids:
                    if eid == "E07":
                        out.append(rb.BenchCase(problem="A2-KMeans", exp_id="E07", variant="seq", input_path=str(SAMPLE_BIN), max_iter=e07_max_iter, threads=1))
                        out.append(rb.BenchCase(problem="A2-KMeans", exp_id="E07", variant="omp_critical", input_path=str(SAMPLE_BIN), max_iter=e07_max_iter, threads=p_opt))
                return out

            def fake_invoke(cmd, env, expected_problem, timeout_sec, cwd, creationflags=0):
                variant = cmd[cmd.index("--variant") + 1]
                threads = int(cmd[cmd.index("--threads") + 1])
                max_iter = int(cmd[cmd.index("--max-iter") + 1])
                call_log.append((variant, threads, max_iter))
                if variant == "omp_critical" and max_iter == 20:
                    return "TIMEOUT", None, "exceeded"
                tc = 100.0 if variant == "seq" else (20.0 if threads == 4 else 10.0)
                if variant == "omp_critical":
                    tc = 40.0
                sse_val = 500.0 if max_iter == 20 else 900.0
                return "OK", {
                    "problem": "A2-KMeans", "n": 2000, "d": 12, "threads": threads,
                    "iters_done": max_iter, "converged": False, "t_io_ms": 1.0,
                    "t_init_ms": 1.0, "t_assign_ms": tc * 0.8, "t_update_ms": tc * 0.2,
                    "t_comm_ms": 0.0, "t_compute_ms": tc, "t_total_ms": tc + 2.0,
                    "ms_per_iter": tc / max_iter, "final_sse": sse_val, "peak_rss_bytes": 1048576,
                }, ""

            with mock.patch.object(rb, "build_experiments", side_effect=fake_build), \
                 mock.patch.object(rb, "validate_prerequisites"), \
                 mock.patch.object(rb, "sha256_and_dims", return_value=("deadbeef", 2000, 12)), \
                 mock.patch.object(rb, "collect_machine_metadata", return_value={
                     "machine_id": "box", "os": "win", "cpu_model": "i5", "physical_cores": 8,
                     "logical_threads": 12, "ram_gb": 16.0, "compiler": "g++", "openmp_macro": "202111",
                     "flags_by_target": {"seq": "-O3", "omp": "-O3 -fopenmp"},
                     "python_version": "3.14", "git_commit": "abc1234", "captured_at_utc": "2026-12-09T00:00:00Z",
                 }), \
                 mock.patch.object(rb, "run_single_invocation", side_effect=fake_invoke):
                rc = rb.main([
                    "--machine-id", "box", "--exp", "E05", "E07", "--p-opt", "auto",
                    "--runs", "2", "--warmup", "1", "--e07-auto-fallback", "--e07-fallback-runs", "5",
                    "--out-dir", str(out_dir),
                ])
            self.assertEqual(rc, 0)
            # omp_critical @ 20-iter timed out on warmup (called once, not 3 times), then fallback ran 5-iter (1+5=6 calls).
            self.assertEqual(call_log.count(("omp_critical", 8, 20)), 1)
            self.assertEqual(call_log.count(("omp_critical", 8, 5)), 6)
            self.assertEqual(call_log.count(("seq", 1, 5)), 6)

            with (out_dir / "summary" / "a2_summary.csv").open("r", encoding="utf-8", newline="") as f:
                srows = list(csv.DictReader(f))
            crit_20 = [r for r in srows if r["exp_id"] == "E07" and r["variant"] == "omp_critical" and r["max_iter"] == "20"][0]
            crit_5 = [r for r in srows if r["exp_id"] == "E07" and r["variant"] == "omp_critical" and r["max_iter"] == "5"][0]
            self.assertEqual((crit_20["status"], crit_20["num_runs"]), ("TIMEOUT", "0"))
            self.assertEqual((crit_5["status"], crit_5["num_runs"]), ("OK", "5"))
            self.assertNotEqual(crit_5["speedup_vs_seq_median"], "")

            with (out_dir / "raw" / "a2_kmeans_runs.csv").open("r", encoding="utf-8", newline="") as f:
                raw_rows = list(csv.DictReader(f))
            crit_5_raw = [
                r for r in raw_rows
                if r["exp_id"] == "E07" and r["variant"] == "omp_critical" and r["max_iter"] == "5" and r["status"] == "OK"
            ]
            self.assertEqual(len(crit_5_raw), 6)
            for row in crit_5_raw:
                self.assertAlmostEqual(float(row["rel_sse_diff_seq"]), 0.0, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
