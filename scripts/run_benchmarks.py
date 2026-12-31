#!/usr/bin/env python3
"""Automated OFAT benchmark harness for A1-Dot and A2-KMeans.

@spec docs/interface_contract.md (§6.2, §8)
Pure Python 3 standard-library implementation so it runs both on Windows 11
workstations and minimal Linux CI runners.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

A1_RAW_COLUMNS = [
    "exp_id", "machine_id", "variant", "n", "threads", "omp_proc_bind",
    "omp_places", "schedule", "chunk", "reps", "run_idx", "is_warmup",
    "t_io_ms", "t_init_ms", "t_compute_ms", "t_total_ms", "bandwidth_gbps",
    "value", "ref_value", "rel_error", "peak_rss_bytes", "status",
    "git_commit", "compiler", "flags", "timestamp_utc",
]

A2_RAW_COLUMNS = [
    "exp_id", "machine_id", "dataset", "bin_sha256", "variant", "init_method",
    "init_parallel", "mode", "max_iter", "tol", "schedule", "chunk", "n", "d",
    "k", "threads", "omp_proc_bind", "omp_places", "seed", "run_idx",
    "is_warmup", "iters_done", "converged", "t_io_ms", "t_init_ms",
    "t_assign_ms", "t_update_ms", "t_comm_ms", "t_compute_ms", "t_total_ms",
    "ms_per_iter", "final_sse", "rel_sse_diff_seq", "peak_rss_bytes",
    "status", "git_commit", "compiler", "flags", "timestamp_utc",
]

SSE_LOG_COLUMNS = [
    "exp_id", "dataset", "variant", "init_method", "init_parallel", "seed",
    "n", "d", "k", "threads", "schedule", "chunk", "run_idx", "iter", "sse",
    "changed_points", "iter_ms",
]

A1_SUMMARY_COLUMNS = [
    "exp_id", "machine_id", "variant", "n", "threads", "schedule", "chunk",
    "num_runs", "t_compute_median_ms", "t_compute_min_ms", "t_compute_max_ms",
    "t_compute_iqr_ms", "t_compute_std_ms", "bandwidth_median_gbps",
    "speedup_vs_seq_median", "speedup_vs_seq_simd_median",
    "efficiency_vs_seq_median", "cost_median", "peak_rss_max_mib", "status",
]

A2_SUMMARY_COLUMNS = [
    "exp_id", "machine_id", "dataset", "variant", "init_method",
    "init_parallel", "mode", "max_iter", "tol", "schedule", "chunk", "n", "d",
    "k", "threads", "num_runs", "t_io_median_ms", "t_init_median_ms",
    "t_assign_median_ms", "t_update_median_ms", "t_comm_median_ms",
    "t_compute_median_ms", "t_compute_min_ms", "t_compute_max_ms",
    "t_compute_iqr_ms", "t_compute_std_ms", "ms_per_iter_median",
    "iters_done_median", "final_sse_median", "speedup_vs_seq_median",
    "speedup_vs_seq_simd_median", "efficiency_vs_seq_median", "cost_median",
    "peak_rss_max_mib", "status",
]

A1_METRIC_CLEAR_COLS = [
    "t_io_ms", "t_init_ms", "t_compute_ms", "t_total_ms", "bandwidth_gbps",
    "value", "ref_value", "rel_error", "peak_rss_bytes",
]

A2_METRIC_CLEAR_COLS = [
    "iters_done", "converged", "t_io_ms", "t_init_ms", "t_assign_ms",
    "t_update_ms", "t_comm_ms", "t_compute_ms", "t_total_ms", "ms_per_iter",
    "final_sse", "rel_sse_diff_seq", "peak_rss_bytes",
]

A2_EXPERIMENTS = [f"E{i:02d}" for i in range(5, 16)]
A1_EXPERIMENTS = ["E01", "E02", "E03", "E04"]
MPI_EXPERIMENTS = ["E17", "E18"]
ALL_EXP_IDS = ["smoke_n100k", *A1_EXPERIMENTS, *A2_EXPERIMENTS, "E16", *MPI_EXPERIMENTS]

A1_REL_ERROR_LIMIT = 1e-11
A1_FLOAT_FIELDS = (
    "t_io_ms", "t_init_ms", "t_compute_ms", "t_total_ms", "bandwidth_gbps",
    "value", "ref_value", "rel_error",
)
REQUIRED_A1_KEYS = {
    "problem", "variant", "n", "threads", "schedule", "chunk", "reps",
    "peak_rss_bytes", *A1_FLOAT_FIELDS,
}

REQUIRED_A2_KEYS = {
    "problem", "variant", "init_method", "init_parallel", "mode", "max_iter",
    "tol", "schedule", "chunk", "n", "d", "k", "threads", "seed",
    "iters_done", "converged", "t_io_ms", "t_init_ms", "t_assign_ms",
    "t_update_ms", "t_comm_ms", "t_compute_ms", "t_total_ms",
    "ms_per_iter", "final_sse", "peak_rss_bytes",
}

BIN_HEADER = struct.Struct("<4sIQQ")

MSYS2_UCRT64_BIN = Path(r"C:\msys64\ucrt64\bin")


@dataclasses.dataclass(frozen=True)
class BenchCase:
    problem: str  # "A1-Dot" or "A2-KMeans"
    exp_id: str
    variant: str
    threads: int = 1
    schedule: str = "static"
    chunk: int = 0
    # A1 fields
    n: int = 1_000_000
    reps: int = 1
    verify: int = 1
    # A2 fields
    input_path: str = ""
    limit_n: int = 0
    limit_d: int = 0
    k: int = 32
    init_method: str = "forgy"
    init_parallel: bool = False
    mode: str = "fixed_iter"
    max_iter: int = 20
    tol: float = 1e-6
    seed: int = 42
    log_sse: bool = False
    runs: Optional[int] = None
    warmup: Optional[int] = None


def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_and_dims(path: Path) -> Tuple[str, int, int]:
    """Computes SHA-256 and validates the 24-byte TTSS binary header."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        header_bytes = f.read(BIN_HEADER.size)
        if len(header_bytes) != BIN_HEADER.size:
            raise ValueError(f"Binary header too short in {path}")
        magic, version, num_points, num_dims = BIN_HEADER.unpack(header_bytes)
        if magic != b"TTSS" or version != 1 or num_points < 1 or num_dims < 1:
            raise ValueError(f"Invalid TTSS header in {path}")
        h.update(header_bytes)
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest(), int(num_points), int(num_dims)


def ensure_runtime_env(base_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    if sys.platform == "win32" and MSYS2_UCRT64_BIN.is_dir():
        msys_str = str(MSYS2_UCRT64_BIN)
        parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
        if not parts or os.path.normcase(parts[0]) != os.path.normcase(msys_str):
            filtered = [p for p in parts if os.path.normcase(p) != os.path.normcase(msys_str)]
            env["PATH"] = os.pathsep.join([msys_str, *filtered])
    return env


def build_child_env(variant: str, omp_env_mode: str, base_env: Dict[str, str]) -> Tuple[Dict[str, str], str, str]:
    env = dict(base_env)
    if variant == "mpi":
        return env, "mpi", "mpi"
    if omp_env_mode == "pin":
        for stale_var in (
            "OMP_THREAD_LIMIT", "OMP_DYNAMIC", "OMP_WAIT_POLICY",
            "OMP_MAX_ACTIVE_LEVELS", "OMP_PROC_BIND", "OMP_PLACES",
            "OMP_NUM_THREADS", "OMP_SCHEDULE",
        ):
            env.pop(stale_var, None)
        if variant.startswith("omp_"):
            env["OMP_PROC_BIND"] = "close"
            env["OMP_PLACES"] = "cores"
    proc_bind = env.get("OMP_PROC_BIND", "").strip() or "unset"
    places = env.get("OMP_PLACES", "").strip() or "unset"
    return env, proc_bind, places


def parse_makefile_flags(makefile_path: Path) -> Dict[str, str]:
    raw_vars: Dict[str, str] = {}
    assign_re = re.compile(r"^([A-Za-z0-9_]+)\s*:=\s*(.*)$")
    if makefile_path.is_file():
        for line in makefile_path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = assign_re.match(line.strip())
            if m:
                raw_vars[m.group(1)] = m.group(2).strip()

    def expand(value: str, depth: int = 0) -> str:
        if depth > 8:
            return value
        return re.sub(
            r"\$\(([A-Za-z0-9_]+)\)",
            lambda match: expand(raw_vars.get(match.group(1), ""), depth + 1),
            value,
        ).strip()

    mapping = {
        "seq": "CXXFLAGS_SEQ",
        "seq_simd": "CXXFLAGS_SEQ_SIMD",
        "omp": "CXXFLAGS_OMP",
        "mpi": "CXXFLAGS_MPI",
        "debug": "CXXFLAGS_DEBUG",
        "asan": "CXXFLAGS_ASAN",
    }
    return {
        target: " ".join(expand(raw_vars.get(var_name, "")).split())
        for target, var_name in mapping.items()
    }


def variant_to_target(variant: str) -> str:
    if variant == "seq":
        return "seq"
    if variant == "seq_simd":
        return "seq_simd"
    if variant == "mpi":
        return "mpi"
    if variant.startswith("omp_"):
        return "omp"
    raise ValueError(f"Unsupported variant: {variant}")


def probe_compiler_and_openmp(env: Dict[str, str]) -> Tuple[str, str]:
    compiler = "unknown"
    openmp_macro = "unknown"
    try:
        res = subprocess.run(
            ["g++", "--version"],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            compiler = res.stdout.strip().splitlines()[0].strip()
    except OSError:
        pass

    try:
        res = subprocess.run(
            ["g++", "-std=c++17", "-fopenmp", "-dM", "-E", "-x", "c++", os.devnull],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            m = re.search(r"#define\s+_OPENMP\s+(\S+)", res.stdout)
            if m:
                openmp_macro = m.group(1)
    except OSError:
        pass
    return compiler, openmp_macro


def probe_git_commit(repo_root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=False,
        )
        if res.returncode != 0:
            return "unknown"
        sha = res.stdout.strip() or "unknown"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=False,
        )
        if dirty.returncode == 0 and dirty.stdout.strip():
            return f"{sha}-dirty"
        return sha
    except OSError:
        return "unknown"


def probe_hardware() -> Tuple[str, int, int, float]:
    logical = os.cpu_count() or 1
    cpu_model = platform.processor() or "unknown"
    physical = logical
    ram_gb = 0.0

    if sys.platform == "win32":
        ps_cmd = (
            "$procs = @(Get-CimInstance Win32_Processor | "
            "Select-Object Name, NumberOfCores, NumberOfLogicalProcessors); "
            "$cs = Get-CimInstance Win32_ComputerSystem | "
            "Select-Object TotalPhysicalMemory; "
            "[pscustomobject]@{procs=$procs; ram=$cs.TotalPhysicalMemory} | "
            "ConvertTo-Json -Compress"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                data = json.loads(res.stdout.strip())
                procs = data.get("procs") or []
                if isinstance(procs, dict):
                    procs = [procs]
                if procs:
                    names = [str(p.get("Name", "")).strip() for p in procs if p.get("Name")]
                    if names:
                        cpu_model = names[0]
                    cores_sum = sum(int(p.get("NumberOfCores") or 0) for p in procs)
                    logical_sum = sum(int(p.get("NumberOfLogicalProcessors") or 0) for p in procs)
                    if cores_sum > 0:
                        physical = cores_sum
                    if logical_sum > 0:
                        logical = logical_sum
                total_mem = int(data.get("ram") or 0)
                if total_mem > 0:
                    ram_gb = round(total_mem / (1024 ** 3), 2)
        except (OSError, ValueError, json.JSONDecodeError):
            pass
        return cpu_model, physical, logical, ram_gb

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        phys_cores = set()
        cur_phys = "0"
        cur_core = None
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name") and cpu_model in ("unknown", "", platform.processor()):
                _, _, val = line.partition(":")
                if val.strip():
                    cpu_model = val.strip()
            elif line.startswith("physical id"):
                cur_phys = line.partition(":")[2].strip()
            elif line.startswith("core id"):
                cur_core = line.partition(":")[2].strip()
            elif not line.strip():
                if cur_core is not None:
                    phys_cores.add((cur_phys, cur_core))
                cur_phys = "0"
                cur_core = None
        if cur_core is not None:
            phys_cores.add((cur_phys, cur_core))
        if phys_cores:
            physical = len(phys_cores)

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                m = re.search(r"(\d+)", line)
                if m:
                    ram_gb = round((int(m.group(1)) * 1024) / (1024 ** 3), 2)
                break
    return cpu_model, physical, logical, ram_gb


def collect_machine_metadata(repo_root: Path, machine_id: str, env: Dict[str, str]) -> Dict[str, object]:
    cpu_model, physical, logical, ram_gb = probe_hardware()
    compiler, openmp_macro = probe_compiler_and_openmp(env)
    return {
        "machine_id": machine_id,
        "os": platform.platform(),
        "cpu_model": cpu_model,
        "physical_cores": physical,
        "logical_threads": logical,
        "ram_gb": ram_gb,
        "compiler": compiler,
        "openmp_macro": openmp_macro,
        "flags_by_target": parse_makefile_flags(repo_root / "Makefile"),
        "python_version": platform.python_version(),
        "git_commit": probe_git_commit(repo_root),
        "captured_at_utc": utc_now_iso(),
    }


def find_mpiexec(env: Dict[str, str]) -> str:
    found = shutil.which("mpiexec", path=env.get("PATH"))
    if found:
        return found
    win_msmpi = Path(r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe")
    if sys.platform == "win32" and win_msmpi.is_file():
        return str(win_msmpi)
    raise FileNotFoundError("mpiexec not found for MPI benchmark case")


def resolve_binary_path(repo_root: Path, problem: str, variant: str) -> Path:
    exe = ".exe" if sys.platform == "win32" else ""
    target = variant_to_target(variant)
    if problem == "A1-Dot":
        name = "dot_mpi_cli" if variant == "mpi" else "dot_cli"
    elif problem == "A2-KMeans":
        name = "kmeans_mpi_cli" if variant == "mpi" else "kmeans_cli"
    else:
        raise ValueError(f"Unsupported problem: {problem}")
    return repo_root / "bin" / target / f"{name}{exe}"


def build_cli_command(
    repo_root: Path,
    case: BenchCase,
    env: Dict[str, str],
    sse_tmp_path: Optional[Path] = None,
) -> List[str]:
    bin_path = resolve_binary_path(repo_root, case.problem, case.variant)
    if case.problem == "A1-Dot":
        args = [
            str(bin_path),
            "--variant", case.variant,
            "--n", str(case.n),
            "--reps", str(case.reps),
            "--verify", str(case.verify),
            "--json",
        ]
        if case.variant == "mpi":
            return [find_mpiexec(env), "-n", str(case.threads), *args]
        args.extend(["--threads", str(case.threads), "--schedule", case.schedule, "--chunk", str(case.chunk)])
        return args

    args = [
        str(bin_path),
        "--input", str(repo_root / case.input_path) if not Path(case.input_path).is_absolute() else case.input_path,
        "--variant", case.variant,
        "--k", str(case.k),
        "--init", case.init_method,
        "--init-omp", "1" if case.init_parallel else "0",
        "--mode", case.mode,
        "--max-iter", str(case.max_iter),
        "--tol", repr(case.tol),
        "--seed", str(case.seed),
        "--json",
    ]
    if case.limit_n > 0:
        args.extend(["--n", str(case.limit_n)])
    if case.limit_d > 0:
        args.extend(["--d", str(case.limit_d)])
    if sse_tmp_path is not None:
        args.extend(["--sse-log", str(sse_tmp_path)])
    if case.variant == "mpi":
        return [find_mpiexec(env), "-n", str(case.threads), *args]
    args.extend(["--threads", str(case.threads), "--schedule", case.schedule, "--chunk", str(case.chunk)])
    return args


def resolve_win_creationflags(win_high_priority: bool) -> int:
    if win_high_priority and sys.platform == "win32":
        return int(getattr(subprocess, "HIGH_PRIORITY_CLASS", 0))
    return 0


def _a1_accuracy_ok(rel_error: float) -> bool:
    return 0.0 <= rel_error < A1_REL_ERROR_LIMIT


def run_single_invocation(
    cmd: Sequence[str],
    env: Dict[str, str],
    expected_problem: str,
    timeout_sec: float,
    cwd: Path,
    creationflags: int = 0,
    a1_probe_threads: int = 0,
) -> Tuple[str, Optional[Dict[str, object]], str]:
    try:
        run_kwargs: Dict[str, object] = {}
        if creationflags and sys.platform == "win32":
            run_kwargs["creationflags"] = creationflags
        proc = subprocess.run(
            list(cmd),
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_sec,
            check=False,
            **run_kwargs,
        )
    except subprocess.TimeoutExpired:
        return "TIMEOUT", None, f"Process exceeded {timeout_sec}s timeout"

    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "").strip()
        return f"ERROR_{proc.returncode}", None, err_msg
    if expected_problem == "A1-Dot":
        stderr = proc.stderr or ""
        warning = re.search(r"^libgomp:.*(?:affinity|OMP_PLACES|OMP_PROC_BIND).*", stderr, re.I | re.M)
        if warning:
            return "ERROR_AFFINITY", None, warning.group()
        if a1_probe_threads:
            effective = dict(re.findall(
                r"^\s*(?:\[host\]\s+)?(OMP_PROC_BIND|OMP_PLACES)\s*=\s*'([^']*)'",
                stderr, re.M,
            ))
            masks = dict(re.findall(r"^TTSS_A1_AFFINITY (\d+) (\S+)[ \t]*$", stderr, re.M))
            if (effective.get("OMP_PROC_BIND", "").lower() != "close"
                    or not effective.get("OMP_PLACES", "").startswith("{")
                    or len(masks) != a1_probe_threads or len(set(masks.values())) != a1_probe_threads):
                return "ERROR_AFFINITY", None, "libgomp did not report close binding with distinct core masks"

    try:
        def _reject_nonfinite(tok: str) -> None:
            raise ValueError(f"Non-standard JSON constant: {tok}")

        payload = json.loads(proc.stdout, parse_constant=_reject_nonfinite)
    except (json.JSONDecodeError, ValueError) as exc:
        return "ERROR_JSON", None, f"Invalid JSON stdout: {exc}"

    if not isinstance(payload, dict) or payload.get("problem") != expected_problem:
        return "ERROR_SCHEMA", None, f"Unexpected JSON payload problem={payload.get('problem') if isinstance(payload, dict) else type(payload)}"
    req_keys = REQUIRED_A1_KEYS if expected_problem == "A1-Dot" else REQUIRED_A2_KEYS
    missing_keys = req_keys - payload.keys()
    if missing_keys:
        return "ERROR_SCHEMA", None, f"Missing JSON keys: {sorted(missing_keys)}"
    if expected_problem == "A1-Dot":
        for field in A1_FLOAT_FIELDS:
            value = payload[field]
            if type(value) not in (float, int) or not -sys.float_info.max <= value <= sys.float_info.max:
                return "ERROR_SCHEMA", None, f"Expected a finite number in {field}, got {value!r}"
        for field in ("n", "threads", "chunk", "reps", "peak_rss_bytes"):
            value = payload[field]
            minimum = 1 if field in ("threads", "reps") else 0
            if type(value) is not int or value < minimum:
                return "ERROR_SCHEMA", None, f"Expected an integer >= {minimum} in {field}, got {value!r}"
        if not _a1_accuracy_ok(payload["rel_error"]):
            return "ERROR_ACCURACY", None, f"rel_error={payload['rel_error']!r} outside [0, {A1_REL_ERROR_LIMIT})"
    return "OK", payload, ""


def allocate_sse_path(
    sse_dir: Path,
    case: BenchCase,
    dataset: str,
    eff_threads: int,
    run_idx: int,
    used_paths: set,
) -> Path:
    base_stem = (
        f"{case.exp_id}_{dataset}_{case.variant}_{case.init_method}"
        f"_p{eff_threads}_s{case.seed}_r{run_idx}"
    )
    candidate = sse_dir / f"{base_stem}.csv"
    if candidate not in used_paths:
        used_paths.add(candidate)
        return candidate
    ext_stem = (
        f"{base_stem}_k{case.k}_{case.schedule}{case.chunk}"
        f"_ip{1 if case.init_parallel else 0}"
    )
    candidate = sse_dir / f"{ext_stem}.csv"
    idx = 2
    while candidate in used_paths:
        candidate = sse_dir / f"{ext_stem}_{idx}.csv"
        idx += 1
    used_paths.add(candidate)
    return candidate


def write_sse_with_metadata(
    raw_sse_path: Path,
    dest_path: Path,
    case: BenchCase,
    dataset: str,
    payload: Dict[str, object],
    run_idx: int,
) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    sched = "mpi" if case.variant == "mpi" else case.schedule
    chunk = 0 if case.variant == "mpi" else case.chunk
    init_p = "1" if case.init_parallel else "0"
    n_val = str(payload["n"])
    d_val = str(payload["d"])
    k_val = str(payload["k"])
    threads_val = str(payload["threads"])

    with raw_sse_path.open("r", encoding="utf-8", newline="") as fin, \
            dest_path.open("w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.writer(fout, lineterminator="\n")
        writer.writerow(SSE_LOG_COLUMNS)
        for row in reader:
            writer.writerow([
                case.exp_id, dataset, case.variant, case.init_method, init_p,
                case.seed, n_val, d_val, k_val, threads_val, sched, chunk,
                run_idx, row["iter"], row["sse"], row["changed_points"],
                row["iter_ms"],
            ])


def format_float_str(value: object) -> str:
    return repr(float(value))


def make_a2_row(
    case: BenchCase,
    machine_id: str,
    dataset: str,
    bin_sha256: str,
    proc_bind: str,
    places: str,
    run_idx: int,
    is_warmup: int,
    status: str,
    payload: Optional[Dict[str, object]],
    git_commit: str,
    compiler: str,
    flags: str,
    timestamp_utc: str,
    eff_n: int = 0,
    eff_d: int = 0,
) -> Dict[str, str]:
    sched = "mpi" if case.variant == "mpi" else case.schedule
    chunk = 0 if case.variant == "mpi" else case.chunk
    fallback_n = str(eff_n) if eff_n > 0 else (str(case.limit_n) if case.limit_n > 0 else "")
    fallback_d = str(eff_d) if eff_d > 0 else (str(case.limit_d) if case.limit_d > 0 else "")
    row: Dict[str, str] = {
        "exp_id": case.exp_id,
        "machine_id": machine_id,
        "dataset": dataset,
        "bin_sha256": bin_sha256,
        "variant": case.variant,
        "init_method": case.init_method,
        "init_parallel": "1" if case.init_parallel else "0",
        "mode": case.mode,
        "max_iter": str(case.max_iter),
        "tol": repr(case.tol),
        "schedule": sched,
        "chunk": str(chunk),
        "n": str(payload["n"]) if (payload is not None and status == "OK") else fallback_n,
        "d": str(payload["d"]) if (payload is not None and status == "OK") else fallback_d,
        "k": str(case.k),
        "threads": str(payload["threads"]) if (payload is not None and status == "OK") else str(case.threads),
        "omp_proc_bind": proc_bind,
        "omp_places": places,
        "seed": str(case.seed),
        "run_idx": str(run_idx),
        "is_warmup": str(is_warmup),
        "status": status,
        "git_commit": git_commit,
        "compiler": compiler,
        "flags": flags,
        "timestamp_utc": timestamp_utc,
    }
    if payload is None or status != "OK":
        for col in A2_METRIC_CLEAR_COLS:
            row[col] = ""
        return row

    row["iters_done"] = str(payload["iters_done"])
    row["converged"] = "1" if payload["converged"] else "0"
    row["t_io_ms"] = format_float_str(payload["t_io_ms"])
    row["t_init_ms"] = format_float_str(payload["t_init_ms"])
    row["t_assign_ms"] = format_float_str(payload["t_assign_ms"])
    row["t_update_ms"] = format_float_str(payload["t_update_ms"])
    row["t_comm_ms"] = format_float_str(payload["t_comm_ms"])
    row["t_compute_ms"] = format_float_str(payload["t_compute_ms"])
    row["t_total_ms"] = format_float_str(payload["t_total_ms"])
    row["ms_per_iter"] = format_float_str(payload["ms_per_iter"])
    row["final_sse"] = format_float_str(payload["final_sse"])
    row["rel_sse_diff_seq"] = ""
    row["peak_rss_bytes"] = str(payload["peak_rss_bytes"])
    return row


def make_a1_row(
    case: BenchCase,
    machine_id: str,
    proc_bind: str,
    places: str,
    run_idx: int,
    is_warmup: int,
    status: str,
    payload: Optional[Dict[str, object]],
    git_commit: str,
    compiler: str,
    flags: str,
    timestamp_utc: str,
) -> Dict[str, str]:
    sched = "mpi" if case.variant == "mpi" else case.schedule
    chunk = 0 if case.variant == "mpi" else case.chunk
    row: Dict[str, str] = {
        "exp_id": case.exp_id,
        "machine_id": machine_id,
        "variant": case.variant,
        "n": str(payload["n"]) if (payload is not None and status == "OK") else str(case.n),
        "threads": str(payload["threads"]) if (payload is not None and status == "OK") else str(case.threads),
        "omp_proc_bind": proc_bind,
        "omp_places": places,
        "schedule": sched,
        "chunk": str(chunk),
        "reps": str(case.reps),
        "run_idx": str(run_idx),
        "is_warmup": str(is_warmup),
        "status": status,
        "git_commit": git_commit,
        "compiler": compiler,
        "flags": flags,
        "timestamp_utc": timestamp_utc,
    }
    if payload is None or status != "OK":
        for col in A1_METRIC_CLEAR_COLS:
            row[col] = ""
        return row

    row["t_io_ms"] = format_float_str(payload["t_io_ms"])
    row["t_init_ms"] = format_float_str(payload["t_init_ms"])
    row["t_compute_ms"] = format_float_str(payload["t_compute_ms"])
    row["t_total_ms"] = format_float_str(payload["t_total_ms"])
    row["bandwidth_gbps"] = format_float_str(payload["bandwidth_gbps"])
    row["value"] = format_float_str(payload["value"])
    row["ref_value"] = format_float_str(payload["ref_value"])
    row["rel_error"] = format_float_str(payload["rel_error"])
    row["peak_rss_bytes"] = str(payload["peak_rss_bytes"])
    return row


def compute_rel_sse_diff_seq(rows: List[Dict[str, str]]) -> None:
    """Populates rel_sse_diff_seq per contract §6.2."""
    seq_measured: Dict[Tuple[str, ...], List[float]] = {}
    seq_warmup: Dict[Tuple[str, ...], List[float]] = {}
    for r in rows:
        if (
            r.get("status") == "OK"
            and r.get("variant") == "seq"
            and r.get("mode") == "fixed_iter"
            and r.get("init_parallel") == "0"
            and r.get("final_sse", "") != ""
        ):
            key = (
                r["exp_id"], r["dataset"], r["n"], r["d"], r["k"],
                r["init_method"], r.get("max_iter", ""), "0", r["seed"],
            )
            bucket = seq_warmup if r.get("is_warmup") == "1" else seq_measured
            bucket.setdefault(key, []).append(float(r["final_sse"]))

    seq_ref: Dict[Tuple[str, ...], float] = {
        k: statistics.median(v) for k, v in seq_warmup.items()
    }
    for k, v in seq_measured.items():
        seq_ref[k] = statistics.median(v)

    for r in rows:
        if (
            r.get("status") == "OK"
            and r.get("mode") == "fixed_iter"
            and r.get("init_parallel") == "0"
            and r.get("final_sse", "") != ""
        ):
            key = (
                r["exp_id"], r["dataset"], r["n"], r["d"], r["k"],
                r["init_method"], r.get("max_iter", ""), "0", r["seed"],
            )
            if key in seq_ref:
                seq_sse = seq_ref[key]
                cur_sse = float(r["final_sse"])
                diff = abs(cur_sse - seq_sse) / max(1.0, abs(seq_sse))
                r["rel_sse_diff_seq"] = f"{diff:.17g}"
            else:
                r["rel_sse_diff_seq"] = ""
        else:
            r["rel_sse_diff_seq"] = ""


def percentile_linear(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _group_status(rows: Sequence[Dict[str, str]]) -> Tuple[str, List[Dict[str, str]]]:
    ok_rows = [r for r in rows if r.get("status") == "OK"]
    has_timeout = any(r.get("status") == "TIMEOUT" for r in rows)
    has_error = any(r.get("status") not in ("OK", "TIMEOUT") for r in rows)
    if has_timeout:
        return ("TIMEOUT" if not ok_rows else "PARTIAL_TIMEOUT"), ok_rows
    if has_error or not ok_rows:
        return ("ERROR" if not ok_rows else "PARTIAL_ERROR"), ok_rows
    return "OK", ok_rows


def _med(rows: Sequence[Dict[str, str]], col: str) -> float:
    return statistics.median(float(r[col]) for r in rows)


def _populate_compute_stats(
    row: Dict[str, str],
    ok_rows: Sequence[Dict[str, str]],
    threads_val: str,
) -> float:
    t_comp = sorted(float(r["t_compute_ms"]) for r in ok_rows)
    med = statistics.median(t_comp)
    iqr = percentile_linear(t_comp, 0.75) - percentile_linear(t_comp, 0.25)
    std = statistics.stdev(t_comp) if len(t_comp) >= 2 else 0.0
    row["t_compute_median_ms"] = repr(med)
    row["t_compute_min_ms"] = repr(t_comp[0])
    row["t_compute_max_ms"] = repr(t_comp[-1])
    row["t_compute_iqr_ms"] = repr(iqr)
    row["t_compute_std_ms"] = repr(std)
    row["cost_median"] = repr(med * float(threads_val))
    peak_max = max(int(r["peak_rss_bytes"]) for r in ok_rows)
    row["peak_rss_max_mib"] = repr(peak_max / (1024.0 * 1024.0))
    return med


def _fill_speedup_columns(
    summary_rows: List[Dict[str, str]],
    columns: Sequence[str],
    base_key_fn,
    seq_base: Dict[Tuple[str, ...], float],
    simd_base: Dict[Tuple[str, ...], float],
) -> None:
    for idx, row in enumerate(summary_rows):
        if row["status"] == "OK":
            med = float(row["t_compute_median_ms"])
            bkey = base_key_fn(row)
            if med > 0.0 and bkey in seq_base:
                sp = seq_base[bkey] / med
                row["speedup_vs_seq_median"] = repr(sp)
                row["efficiency_vs_seq_median"] = repr(sp / float(row["threads"]))
            else:
                row["speedup_vs_seq_median"] = ""
                row["efficiency_vs_seq_median"] = ""
            row["speedup_vs_seq_simd_median"] = (
                repr(simd_base[bkey] / med) if (med > 0.0 and bkey in simd_base) else ""
            )
        summary_rows[idx] = {c: row.get(c, "") for c in columns}


def build_a1_summary(raw_rows: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    measured = [r for r in raw_rows if r.get("is_warmup") == "0"]
    key_cols = ["exp_id", "machine_id", "variant", "n", "threads", "schedule", "chunk"]
    grouped: Dict[Tuple[str, ...], List[Dict[str, str]]] = {}
    for r in measured:
        if r.get("status") == "OK":
            # CSV đã có từ lượt chạy cũ cũng phải qua ngưỡng trước khi làm baseline.
            try:
                valid_accuracy = _a1_accuracy_ok(float(r.get("rel_error", "")))
            except ValueError:
                valid_accuracy = False
            if not valid_accuracy:
                r = {**r, "status": "ERROR_ACCURACY"}
        grouped.setdefault(tuple(r[c] for c in key_cols), []).append(r)

    summary_rows: List[Dict[str, str]] = []
    seq_base: Dict[Tuple[str, ...], float] = {}
    simd_base: Dict[Tuple[str, ...], float] = {}

    for key, rows in grouped.items():
        status, ok_rows = _group_status(rows)
        exp_id, machine_id, variant, n_val, threads_val, sched, chunk = key
        row = {
            "exp_id": exp_id,
            "machine_id": machine_id,
            "variant": variant,
            "n": n_val,
            "threads": threads_val,
            "schedule": sched,
            "chunk": chunk,
            "num_runs": str(len(ok_rows)),
            "status": status,
        }
        if status == "OK":
            med = _populate_compute_stats(row, ok_rows, threads_val)
            row["bandwidth_median_gbps"] = repr(_med(ok_rows, "bandwidth_gbps"))
            bkey = (exp_id, machine_id, n_val)
            if variant == "seq" and med > 0.0:
                seq_base[bkey] = med
            elif variant == "seq_simd" and med > 0.0:
                simd_base[bkey] = med
        summary_rows.append(row)

    _fill_speedup_columns(
        summary_rows,
        A1_SUMMARY_COLUMNS,
        lambda row: (row["exp_id"], row["machine_id"], row["n"]),
        seq_base,
        simd_base,
    )
    return summary_rows


def build_a2_summary(raw_rows: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    measured = [r for r in raw_rows if r.get("is_warmup") == "0"]
    key_cols = [
        "exp_id", "machine_id", "dataset", "variant", "init_method",
        "init_parallel", "mode", "max_iter", "tol", "schedule", "chunk",
        "n", "d", "k", "threads",
    ]
    grouped: Dict[Tuple[str, ...], List[Dict[str, str]]] = {}
    for r in measured:
        grouped.setdefault(tuple(r[c] for c in key_cols), []).append(r)

    summary_rows: List[Dict[str, str]] = []
    seq_base: Dict[Tuple[str, ...], float] = {}
    simd_base: Dict[Tuple[str, ...], float] = {}

    def a2_base_key(row: Dict[str, str]) -> Tuple[str, ...]:
        return (
            row["exp_id"], row["machine_id"], row["dataset"],
            row["init_method"], row["mode"], row["max_iter"], row["tol"],
            row["n"], row["d"], row["k"],
        )

    for key, rows in grouped.items():
        status, ok_rows = _group_status(rows)
        row = dict(zip(key_cols, key))
        row["num_runs"] = str(len(ok_rows))
        row["status"] = status
        if status == "OK":
            med = _populate_compute_stats(row, ok_rows, row["threads"])
            row["t_io_median_ms"] = repr(_med(ok_rows, "t_io_ms"))
            row["t_init_median_ms"] = repr(_med(ok_rows, "t_init_ms"))
            row["t_assign_median_ms"] = repr(_med(ok_rows, "t_assign_ms"))
            row["t_update_median_ms"] = repr(_med(ok_rows, "t_update_ms"))
            row["t_comm_median_ms"] = repr(_med(ok_rows, "t_comm_ms"))
            row["ms_per_iter_median"] = repr(_med(ok_rows, "ms_per_iter"))
            row["iters_done_median"] = repr(_med(ok_rows, "iters_done"))
            row["final_sse_median"] = repr(_med(ok_rows, "final_sse"))

            bkey = a2_base_key(row)
            if row["variant"] == "seq" and med > 0.0:
                seq_base[bkey] = med
            elif row["variant"] == "seq_simd" and med > 0.0:
                simd_base[bkey] = med
        summary_rows.append(row)

    _fill_speedup_columns(
        summary_rows,
        A2_SUMMARY_COLUMNS,
        a2_base_key,
        seq_base,
        simd_base,
    )
    return summary_rows


def read_existing_csv(path: Path, exclude_exp_ids: set) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    kept: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("exp_id") not in exclude_exp_ids:
                kept.append(dict(row))
    return kept


def write_csv_rows(path: Path, columns: Sequence[str], rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in columns})


def build_experiments(
    exp_ids: Sequence[str],
    p_opt: int,
    threads_list: Sequence[int],
    e07_max_iter: int = 20,
    e15_seeds: Sequence[int] = (42, 43, 44, 45, 46),
) -> List[BenchCase]:
    cases: List[BenchCase] = []
    f_100k = "data/processed/susy_n100000_d18.bin"
    f_1m = "data/processed/susy_n1000000_d18.bin"
    f_5m = "data/processed/susy_n5000000_d18.bin"

    for exp_id in exp_ids:
        if exp_id == "smoke_n100k":
            for v in ("seq", "seq_simd", "omp_critical", "omp_atomic", "omp_thread_local", "omp_fused_padded_simd"):
                t = 1 if v in ("seq", "seq_simd") else p_opt
                cases.append(BenchCase(
                    problem="A2-KMeans", exp_id="smoke_n100k", variant=v,
                    input_path=f_100k, k=32, init_method="forgy",
                    init_parallel=False, mode="fixed_iter", max_iter=5,
                    threads=t, seed=42, log_sse=True,
                ))
            for v, t, init_p in (
                ("seq", 1, False),
                ("omp_fused_padded_simd", p_opt, False),
                ("omp_fused_padded_simd", p_opt, True),
            ):
                cases.append(BenchCase(
                    problem="A2-KMeans", exp_id="smoke_n100k", variant=v,
                    input_path=f_100k, k=32, init_method="kmeanspp",
                    init_parallel=init_p, mode="tol", max_iter=20, tol=1e-6,
                    threads=t, seed=42, log_sse=True,
                ))
        elif exp_id == "E05":
            cases.append(BenchCase(problem="A2-KMeans", exp_id="E05", variant="seq", input_path=f_5m, threads=1))
            cases.append(BenchCase(problem="A2-KMeans", exp_id="E05", variant="seq_simd", input_path=f_5m, threads=1))
            for v in ("omp_thread_local", "omp_fused_padded_simd"):
                for p in threads_list:
                    cases.append(BenchCase(problem="A2-KMeans", exp_id="E05", variant=v, input_path=f_5m, threads=p))
        elif exp_id == "E06":
            cases.append(BenchCase(problem="A2-KMeans", exp_id="E06", variant="seq", input_path=f_100k, threads=1))
            for v in ("omp_critical", "omp_atomic", "omp_thread_local", "omp_fused_padded_simd"):
                cases.append(BenchCase(problem="A2-KMeans", exp_id="E06", variant=v, input_path=f_100k, threads=p_opt))
        elif exp_id == "E07":
            cases.append(BenchCase(problem="A2-KMeans", exp_id="E07", variant="seq", input_path=f_1m, max_iter=e07_max_iter, threads=1))
            for v in ("omp_critical", "omp_atomic", "omp_thread_local", "omp_fused_padded_simd"):
                cases.append(BenchCase(problem="A2-KMeans", exp_id="E07", variant=v, input_path=f_1m, max_iter=e07_max_iter, threads=p_opt))
        elif exp_id == "E08":
            for path in (
                "data/processed/synthetic_uniform_n1000000_d18_k32.bin",
                "data/processed/synthetic_skewed_n1000000_d18_k32.bin",
            ):
                cases.append(BenchCase(problem="A2-KMeans", exp_id="E08", variant="seq", input_path=path, threads=1))
                for v in ("omp_thread_local", "omp_fused_padded_simd"):
                    for sched, chunk in (("static", 0), ("dynamic", 1024), ("guided", 1024)):
                        cases.append(BenchCase(
                            problem="A2-KMeans", exp_id="E08", variant=v,
                            input_path=path, threads=p_opt, schedule=sched, chunk=chunk,
                        ))
        elif exp_id in ("E09", "E10", "E11"):
            path = {"E09": f_100k, "E10": f_1m, "E11": f_5m}[exp_id]
            for v in ("seq", "seq_simd", "omp_thread_local", "omp_fused_padded_simd"):
                t = 1 if v in ("seq", "seq_simd") else p_opt
                cases.append(BenchCase(problem="A2-KMeans", exp_id=exp_id, variant=v, input_path=path, threads=t))
        elif exp_id == "E12":
            for d_val in (4, 8, 12, 18):
                path = f"data/processed/susy_n1000000_d{d_val}.bin"
                for v in ("seq", "seq_simd", "omp_thread_local", "omp_fused_padded_simd"):
                    t = 1 if v in ("seq", "seq_simd") else p_opt
                    cases.append(BenchCase(problem="A2-KMeans", exp_id="E12", variant=v, input_path=path, threads=t))
        elif exp_id == "E13":
            for k_val in (8, 32, 128):
                for v in ("seq", "seq_simd", "omp_thread_local", "omp_fused_padded_simd"):
                    t = 1 if v in ("seq", "seq_simd") else p_opt
                    cases.append(BenchCase(problem="A2-KMeans", exp_id="E13", variant=v, input_path=f_1m, k=k_val, threads=t))
        elif exp_id == "E14":
            for path in (f_100k, f_5m):
                for k_val in (32, 128):
                    cases.append(BenchCase(
                        problem="A2-KMeans", exp_id="E14", variant="seq",
                        input_path=path, k=k_val, init_method="kmeanspp",
                        init_parallel=False, mode="fixed_iter", max_iter=1, threads=1,
                    ))
                    for t, init_p in ((1, True), (p_opt, True)):
                        cases.append(BenchCase(
                            problem="A2-KMeans", exp_id="E14", variant="omp_thread_local",
                            input_path=path, k=k_val, init_method="kmeanspp",
                            init_parallel=init_p, mode="fixed_iter", max_iter=1, threads=t,
                        ))
        elif exp_id == "E15":
            for seed in e15_seeds:
                for init_m in ("forgy", "kmeanspp"):
                    cases.append(BenchCase(
                        problem="A2-KMeans", exp_id="E15", variant="seq",
                        input_path=f_1m, k=32, init_method=init_m,
                        init_parallel=False, mode="tol", max_iter=100, tol=1e-6,
                        threads=1, seed=seed, log_sse=True,
                    ))
                    cases.append(BenchCase(
                        problem="A2-KMeans", exp_id="E15", variant="omp_fused_padded_simd",
                        input_path=f_1m, k=32, init_method=init_m,
                        init_parallel=(init_m == "kmeanspp"), mode="tol",
                        max_iter=100, tol=1e-6, threads=p_opt, seed=seed, log_sse=True,
                    ))
        elif exp_id == "E16":
            for d_val in (8, 32, 64):
                path = f"data/processed/synthetic_uniform_n1000000_d{d_val}_k32.bin"
                for v in ("seq", "omp_thread_local", "omp_fused_padded_simd"):
                    t = 1 if v == "seq" else p_opt
                    cases.append(BenchCase(problem="A2-KMeans", exp_id="E16", variant=v, input_path=path, threads=t))
        elif exp_id in ("E01", "E02", "E03"):
            n_val = {"E01": 1_000_000, "E02": 10_000_000, "E03": 50_000_000}[exp_id]
            reps = 10 if exp_id == "E01" else 1
            for v in ("seq", "seq_simd"):
                cases.append(BenchCase(problem="A1-Dot", exp_id=exp_id, variant=v, n=n_val, reps=reps, threads=1))
            for v in ("omp_false_sharing", "omp_padded", "omp_reduction"):
                for p in threads_list:
                    cases.append(BenchCase(problem="A1-Dot", exp_id=exp_id, variant=v, n=n_val, reps=reps, threads=p))
        elif exp_id == "E04":
            for v in ("omp_false_sharing", "omp_padded"):
                for p in threads_list:
                    cases.append(BenchCase(problem="A1-Dot", exp_id="E04", variant=v, n=50_000_000, reps=1, threads=p))
        elif exp_id == "E17":
            for v in ("seq", "omp_reduction", "mpi"):
                p_vals = [1] if v == "seq" else list(threads_list)
                for p in p_vals:
                    cases.append(BenchCase(problem="A1-Dot", exp_id="E17", variant=v, n=10_000_000, reps=1, threads=p))
        elif exp_id == "E18":
            for k_val in (32, 128):
                cases.append(BenchCase(problem="A2-KMeans", exp_id="E18", variant="seq", input_path=f_1m, k=k_val, threads=1))
                for v in ("omp_thread_local", "omp_fused_padded_simd", "mpi"):
                    for p in (1, 2, 4, 8):
                        cases.append(BenchCase(problem="A2-KMeans", exp_id="E18", variant=v, input_path=f_1m, k=k_val, threads=p))
    return cases


def maybe_generate_synthetic(repo_root: Path, cases: Sequence[BenchCase], env: Dict[str, str]) -> None:
    specs = {
        "data/processed/synthetic_uniform_n1000000_d18_k32.bin": ("uniform", 1_000_000, 18, 32),
        "data/processed/synthetic_skewed_n1000000_d18_k32.bin": ("skewed", 1_000_000, 18, 32),
        "data/processed/synthetic_uniform_n1000000_d8_k32.bin": ("uniform", 1_000_000, 8, 32),
        "data/processed/synthetic_uniform_n1000000_d32_k32.bin": ("uniform", 1_000_000, 32, 32),
        "data/processed/synthetic_uniform_n1000000_d64_k32.bin": ("uniform", 1_000_000, 64, 32),
    }
    needed = {c.input_path for c in cases if c.input_path in specs}
    for rel_path in sorted(needed):
        full_path = repo_root / rel_path
        if full_path.is_file():
            continue
        dist, n_val, d_val, k_val = specs[rel_path]
        cmd = [
            sys.executable,
            str(repo_root / "scripts" / "gen_large_synthetic.py"),
            "--dist", dist,
            "--n", str(n_val),
            "--d", str(d_val),
            "--k", str(k_val),
            "--out", str(full_path),
        ]
        subprocess.run(cmd, env=env, check=True)


def validate_prerequisites(repo_root: Path, cases: Sequence[BenchCase], env: Dict[str, str]) -> None:
    missing: List[str] = []
    seen_bins = set()
    seen_inputs = set()
    for c in cases:
        bin_path = resolve_binary_path(repo_root, c.problem, c.variant)
        if bin_path not in seen_bins:
            seen_bins.add(bin_path)
            if not bin_path.is_file():
                missing.append(f"missing binary: {bin_path}")
        if c.variant == "mpi":
            try:
                find_mpiexec(env)
            except FileNotFoundError as exc:
                missing.append(str(exc))
        if c.problem == "A2-KMeans":
            inp = Path(c.input_path) if Path(c.input_path).is_absolute() else (repo_root / c.input_path)
            if inp not in seen_inputs:
                seen_inputs.add(inp)
                if not inp.is_file():
                    missing.append(f"missing input dataset: {inp}")
    if missing:
        raise FileNotFoundError("; ".join(missing))


def verify_a1_openmp_affinity(
    repo_root: Path, cases: Sequence[BenchCase], env: Dict[str, str], args: argparse.Namespace,
) -> None:
    omp_case = max(
        (c for c in cases if c.problem == "A1-Dot" and c.variant.startswith("omp_")),
        key=lambda c: c.threads, default=None,
    )
    if omp_case is None:
        return
    child_env, bind, places = build_child_env(omp_case.variant, args.omp_env, env)
    if (bind.lower(), places.lower()) != ("close", "cores"):
        return

    # Use the same executable and runtime in a separate process before collecting timings.
    probe = dataclasses.replace(omp_case, n=1, threads=min(2, omp_case.threads), reps=1, verify=1)
    child_env.update(
        OMP_DISPLAY_ENV="TRUE", OMP_DISPLAY_AFFINITY="TRUE",
        OMP_AFFINITY_FORMAT="TTSS_A1_AFFINITY %n %A",
    )
    status, _, diag = run_single_invocation(
        build_cli_command(repo_root, probe, child_env), child_env, probe.problem,
        args.timeout, repo_root, a1_probe_threads=probe.threads,
    )
    if status != "OK":
        raise RuntimeError(
            f"A1 OpenMP affinity preflight failed ({status}): {diag}. "
            "For an approved unpinned run, set OMP_PROC_BIND=false, unset OMP_PLACES "
            "and GOMP_CPU_AFFINITY, and pass --omp-env inherit."
        )


def select_p_opt_from_e05(e05_raw_rows: Sequence[Dict[str, str]], physical_cores: int) -> int:
    """Chooses p_opt (>1) from E05 omp_fused_padded_simd medians; prefers physical_cores within 3%."""
    summary = build_a2_summary(e05_raw_rows)
    candidates = [
        r for r in summary
        if r.get("exp_id") == "E05"
        and r.get("status") == "OK"
        and r.get("variant") == "omp_fused_padded_simd"
        and int(r.get("threads") or 0) > 1
        and r.get("t_compute_median_ms", "") != ""
    ]
    if not candidates:
        return physical_cores
    best = min(candidates, key=lambda r: (float(r["t_compute_median_ms"]), int(r["threads"])))
    best_p = int(best["threads"])
    best_ms = float(best["t_compute_median_ms"])
    phys_row = next((r for r in candidates if int(r["threads"]) == physical_cores), None)
    if phys_row is not None:
        phys_ms = float(phys_row["t_compute_median_ms"])
        if phys_ms > 0.0 and (phys_ms - best_ms) / phys_ms < 0.03:
            return physical_cores
    return best_p


def filter_cases_by_variants(cases: Sequence[BenchCase], variants: Optional[Sequence[str]]) -> List[BenchCase]:
    if not variants:
        return list(cases)
    allowed = set(variants)
    return [c for c in cases if c.variant in allowed]


def _run_case_batch(
    cases: Sequence[BenchCase],
    repo_root: Path,
    machine_id: str,
    args: argparse.Namespace,
    env: Dict[str, str],
    flags_by_target: Dict[str, str],
    git_commit: str,
    compiler: str,
    sse_dir: Path,
    tmp_dir: Path,
    batch_tag: str,
    bin_cache: Dict[Path, Tuple[str, int, int]],
    used_sse_paths: set,
    new_a1_rows: List[Dict[str, str]],
    new_a2_rows: List[Dict[str, str]],
) -> Tuple[int, List[BenchCase]]:
    hard_errors = 0
    timed_out_cases: List[BenchCase] = []
    abort_on_timeout = getattr(args, "abort_case_on_timeout", True)
    creationflags = resolve_win_creationflags(getattr(args, "win_high_priority", False))
    invoke_kwargs: Dict[str, object] = {"creationflags": creationflags} if creationflags else {}

    for case_idx, case in enumerate(cases):
        target = variant_to_target(case.variant)
        flags = flags_by_target.get(target, "")
        child_env, proc_bind, places = build_child_env(case.variant, args.omp_env, env)
        n_warm = args.warmup if case.warmup is None else case.warmup
        n_meas = args.runs if case.runs is None else case.runs

        dataset = ""
        bin_sha = ""
        eff_n = 0
        eff_d = 0
        if case.problem == "A2-KMeans":
            inp = Path(case.input_path) if Path(case.input_path).is_absolute() else (repo_root / case.input_path)
            dataset = inp.stem
            if inp not in bin_cache:
                bin_cache[inp] = sha256_and_dims(inp)
            bin_sha, file_n, file_d = bin_cache[inp]
            eff_n = case.limit_n if case.limit_n > 0 else file_n
            eff_d = case.limit_d if case.limit_d > 0 else file_d

        run_indices: List[Tuple[int, int]] = [(0, 1) for _ in range(n_warm)]
        for r_idx in range(1, n_meas + 1):
            run_indices.append((r_idx, 0))

        case_timed_out = False
        for seq_pos, (run_idx, is_warmup) in enumerate(run_indices):
            if case_timed_out and abort_on_timeout:
                ts = utc_now_iso()
                if case.problem == "A1-Dot":
                    new_a1_rows.append(make_a1_row(
                        case, machine_id, proc_bind, places, run_idx, is_warmup,
                        "TIMEOUT", None, git_commit, compiler, flags, ts,
                    ))
                else:
                    new_a2_rows.append(make_a2_row(
                        case, machine_id, dataset, bin_sha, proc_bind, places,
                        run_idx, is_warmup, "TIMEOUT", None, git_commit, compiler,
                        flags, ts, eff_n=eff_n, eff_d=eff_d,
                    ))
                continue

            want_sse = (
                case.problem == "A2-KMeans"
                and is_warmup == 0
                and (
                    args.sse_log_mode == "all"
                    or (args.sse_log_mode == "contract" and case.log_sse)
                )
            )
            tmp_sse = (tmp_dir / f"sse_{batch_tag}_{case_idx}_{seq_pos}.csv") if want_sse else None
            cmd = build_cli_command(repo_root, case, child_env, tmp_sse)
            status, payload, diag = run_single_invocation(
                cmd, child_env, case.problem, args.timeout, repo_root, **invoke_kwargs,
            )
            if case.problem == "A1-Dot" and status == "OK" and payload is not None:
                expected = {
                    "variant": "omp_false_sharing" if case.variant == "omp_fs" else case.variant,
                    "n": case.n, "reps": case.reps, "threads": case.threads,
                    "schedule": "mpi" if case.variant == "mpi" else case.schedule,
                    "chunk": 0 if case.variant == "mpi" else case.chunk,
                }
                mismatches = [field for field, value in expected.items() if payload[field] != value]
                if mismatches:
                    status, payload, diag = "ERROR_SCHEMA", None, f"A1 case mismatch: {', '.join(mismatches)}"
                elif case.verify != 1:
                    status, payload, diag = "ERROR_ACCURACY", None, "A1 benchmark requires --verify 1"
            ts = utc_now_iso()
            if status != "OK":
                if status == "TIMEOUT":
                    case_timed_out = True
                    print(f"[TIMEOUT] {case.exp_id} {case.variant} p={case.threads} run={run_idx}: {diag}", file=sys.stderr)
                else:
                    hard_errors += 1
                    print(f"[{status}] {case.exp_id} {case.variant} p={case.threads} run={run_idx}: {diag}", file=sys.stderr)

            if case.problem == "A1-Dot":
                new_a1_rows.append(make_a1_row(
                    case, machine_id, proc_bind, places, run_idx, is_warmup,
                    status, payload, git_commit, compiler, flags, ts,
                ))
            else:
                if want_sse and status == "OK" and payload is not None and tmp_sse is not None and tmp_sse.is_file():
                    dest_sse = allocate_sse_path(
                        sse_dir, case, dataset, int(payload["threads"]), run_idx, used_sse_paths,
                    )
                    write_sse_with_metadata(tmp_sse, dest_sse, case, dataset, payload, run_idx)
                new_a2_rows.append(make_a2_row(
                    case, machine_id, dataset, bin_sha, proc_bind, places,
                    run_idx, is_warmup, status, payload, git_commit, compiler,
                    flags, ts, eff_n=eff_n, eff_d=eff_d,
                ))
        if case_timed_out:
            timed_out_cases.append(case)
    return hard_errors, timed_out_cases


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machine-id", default=None, help="Machine identifier (e.g. a2_i5_13420h, a1_i7)")
    p.add_argument("--exp", nargs="+", choices=ALL_EXP_IDS, default=None, help="Experiment IDs to run")
    p.add_argument("--suite", choices=["a1", "a2", "smoke"], default=None, help="Preset experiment suite")
    p.add_argument("--variants", nargs="+", default=None, help="Optional subset of variants to execute")
    p.add_argument("--out-dir", default="results/a2", help="Output base directory (default: results/a2)")
    p.add_argument("--runs", type=int, default=7, help="Measured runs per config (default: 7)")
    p.add_argument("--warmup", type=int, default=1, help="Warmup runs per config (default: 1)")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-invocation timeout in seconds (default: 120)")
    p.add_argument("--p-opt", default=None, help="Optimal thread count for E06-E15, or 'auto' from E05")
    p.add_argument("--threads-list", default="1,2,4,8,12", help="Comma-separated p sweep list")
    p.add_argument("--e07-max-iter", type=int, default=20, help="max_iter override for E07 (default: 20)")
    p.add_argument("--e07-auto-fallback", action="store_true", help="Run 5-iter E07 fallback on timed-out variants")
    p.add_argument("--e07-fallback-runs", type=int, default=5, help="Measured runs for E07 5-iter fallback (default: 5)")
    p.add_argument("--no-abort-case-on-timeout", action="store_false", dest="abort_case_on_timeout",
                   help="Continue running remaining trials of a case after a TIMEOUT")
    p.set_defaults(abort_case_on_timeout=True)
    p.add_argument("--sse-log-mode", choices=["contract", "all", "off"], default="contract")
    p.add_argument("--omp-env", choices=["pin", "inherit"], default="pin")
    p.add_argument("--win-high-priority", action="store_true",
                   help="Use Windows HIGH_PRIORITY_CLASS for child benchmark processes")
    p.add_argument("--append", action="store_true", help="Preserve other exp_ids already in output CSVs")
    p.add_argument("--generate-missing-synth", action="store_true", help="Generate missing 1M synthetic .bin files")
    p.add_argument("--metadata-only", action="store_true", help="Only write machine_<id>.json and exit")
    return p.parse_args(argv)


def write_machine_metadata(meta_path: Path, meta: Dict[str, object]) -> None:
    """Persist machine metadata JSON with LF endings."""
    with meta_path.open("w", encoding="utf-8", newline="\n") as mf:
        mf.write(json.dumps(meta, indent=2) + "\n")
    print(f"[INFO] Wrote machine metadata to {meta_path}")


def execute_benchmarks(args: argparse.Namespace, repo_root: Path) -> int:
    if args.runs < 0 or args.warmup < 0 or args.timeout <= 0.0 or args.e07_fallback_runs < 1:
        raise ValueError("Require runs >= 0, warmup >= 0, timeout > 0, e07_fallback_runs >= 1")
    threads_list = [int(x.strip()) for x in args.threads_list.split(",") if x.strip()]
    if not threads_list or any(p < 1 for p in threads_list):
        raise ValueError("Require positive integers in --threads-list")

    env = ensure_runtime_env()
    machine_id = args.machine_id or ("smoke" if args.suite == "smoke" or args.exp == ["smoke_n100k"] else "local")
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else (repo_root / args.out_dir)
    raw_dir = out_dir / "raw"
    sse_dir = raw_dir / "sse"
    summary_dir = out_dir / "summary"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    meta = collect_machine_metadata(repo_root, machine_id, env)
    meta_path = raw_dir / f"machine_{machine_id}.json"
    if args.metadata_only:
        write_machine_metadata(meta_path, meta)
        return 0

    exp_ids: List[str] = []
    if args.exp:
        exp_ids = list(dict.fromkeys(args.exp))
    elif args.suite == "a1":
        exp_ids = list(A1_EXPERIMENTS)
    elif args.suite == "a2":
        exp_ids = list(A2_EXPERIMENTS)
    elif args.suite == "smoke":
        exp_ids = ["smoke_n100k"]
    else:
        raise ValueError("Specify --exp, --suite, or --metadata-only")

    auto_p_opt = str(args.p_opt).lower() == "auto" if args.p_opt is not None else False
    if auto_p_opt:
        if "E05" not in exp_ids:
            raise ValueError("--p-opt auto requires E05 in --exp or --suite")
        p_opt = int(meta["physical_cores"])
    else:
        p_opt = int(args.p_opt) if args.p_opt is not None else int(meta["physical_cores"])
    if p_opt < 1:
        raise ValueError("--p-opt must be >= 1")

    flags_by_target: Dict[str, str] = meta["flags_by_target"]  # type: ignore[assignment]
    git_commit = str(meta["git_commit"])
    compiler = str(meta["compiler"])
    bin_cache: Dict[Path, Tuple[str, int, int]] = {}
    new_a1_rows: List[Dict[str, str]] = []
    new_a2_rows: List[Dict[str, str]] = []
    used_sse_paths: set = set()
    hard_errors = 0
    executed_cases: List[BenchCase] = []

    with tempfile.TemporaryDirectory(prefix="ttss_sse_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        if auto_p_opt:
            e05_cases = filter_cases_by_variants(
                build_experiments(exp_ids=["E05"], p_opt=p_opt, threads_list=threads_list, e07_max_iter=args.e07_max_iter),
                args.variants,
            )
            rest_exp_ids = [e for e in exp_ids if e != "E05"]
            rest_preview = filter_cases_by_variants(
                build_experiments(exp_ids=rest_exp_ids, p_opt=p_opt, threads_list=threads_list, e07_max_iter=args.e07_max_iter),
                args.variants,
            )
            if args.generate_missing_synth:
                maybe_generate_synthetic(repo_root, e05_cases + rest_preview, env)
            validate_prerequisites(repo_root, e05_cases + rest_preview, env)
            verify_a1_openmp_affinity(repo_root, rest_preview, env, args)
            write_machine_metadata(meta_path, meta)

            errs_05, _ = _run_case_batch(
                e05_cases, repo_root, machine_id, args, env, flags_by_target,
                git_commit, compiler, sse_dir, tmp_dir, "e05",
                bin_cache, used_sse_paths, new_a1_rows, new_a2_rows,
            )
            hard_errors += errs_05
            executed_cases.extend(e05_cases)
            p_opt = select_p_opt_from_e05(new_a2_rows, int(meta["physical_cores"]))
            print(f"[INFO] Auto-selected p_opt={p_opt} from E05", file=sys.stderr)
            phase2_cases = filter_cases_by_variants(
                build_experiments(exp_ids=rest_exp_ids, p_opt=p_opt, threads_list=threads_list, e07_max_iter=args.e07_max_iter),
                args.variants,
            )
        else:
            phase2_cases = filter_cases_by_variants(
                build_experiments(exp_ids=exp_ids, p_opt=p_opt, threads_list=threads_list, e07_max_iter=args.e07_max_iter),
                args.variants,
            )
            if args.generate_missing_synth:
                maybe_generate_synthetic(repo_root, phase2_cases, env)
            validate_prerequisites(repo_root, phase2_cases, env)
            verify_a1_openmp_affinity(repo_root, phase2_cases, env, args)
            write_machine_metadata(meta_path, meta)

        if phase2_cases:
            errs_p2, to_cases = _run_case_batch(
                phase2_cases, repo_root, machine_id, args, env, flags_by_target,
                git_commit, compiler, sse_dir, tmp_dir, "main",
                bin_cache, used_sse_paths, new_a1_rows, new_a2_rows,
            )
            hard_errors += errs_p2
            executed_cases.extend(phase2_cases)
        else:
            to_cases = []

        e07_to = [c for c in to_cases if c.exp_id == "E07" and c.max_iter > 5]
        if getattr(args, "e07_auto_fallback", False) and e07_to:
            fb_runs = max(5, args.e07_fallback_runs)
            fb_cases: List[BenchCase] = []
            seq_permitted = (not args.variants) or ("seq" in args.variants)
            if seq_permitted and not any(
                c.exp_id == "E07" and c.variant == "seq" and c.max_iter == 5 for c in phase2_cases
            ):
                fb_cases.append(BenchCase(
                    problem="A2-KMeans", exp_id="E07", variant="seq",
                    input_path=e07_to[0].input_path, max_iter=5, threads=1,
                    runs=fb_runs, warmup=max(1, args.warmup),
                ))
            for tc in e07_to:
                if tc.variant != "seq":
                    fb_cases.append(dataclasses.replace(
                        tc, max_iter=5, runs=fb_runs, warmup=max(1, args.warmup),
                    ))
            validate_prerequisites(repo_root, fb_cases, env)
            errs_fb, _ = _run_case_batch(
                fb_cases, repo_root, machine_id, args, env, flags_by_target,
                git_commit, compiler, sse_dir, tmp_dir, "e07fb",
                bin_cache, used_sse_paths, new_a1_rows, new_a2_rows,
            )
            hard_errors += errs_fb
            executed_cases.extend(fb_cases)

    ran_exp_set = set(exp_ids)
    if any(c.problem == "A1-Dot" for c in executed_cases):
        a1_raw_path = raw_dir / "a1_dot_runs.csv"
        prior = read_existing_csv(a1_raw_path, ran_exp_set) if args.append else []
        all_a1 = prior + new_a1_rows
        write_csv_rows(a1_raw_path, A1_RAW_COLUMNS, all_a1)
        write_csv_rows(summary_dir / "a1_summary.csv", A1_SUMMARY_COLUMNS, build_a1_summary(all_a1))
        print(f"[OK] Wrote {len(new_a1_rows)} A1 rows -> {a1_raw_path}")

    if any(c.problem == "A2-KMeans" for c in executed_cases):
        a2_raw_path = raw_dir / "a2_kmeans_runs.csv"
        prior = read_existing_csv(a2_raw_path, ran_exp_set) if args.append else []
        all_a2 = prior + new_a2_rows
        compute_rel_sse_diff_seq(all_a2)
        write_csv_rows(a2_raw_path, A2_RAW_COLUMNS, all_a2)
        write_csv_rows(summary_dir / "a2_summary.csv", A2_SUMMARY_COLUMNS, build_a2_summary(all_a2))
        print(f"[OK] Wrote {len(new_a2_rows)} A2 rows -> {a2_raw_path}")

    return 1 if hard_errors > 0 else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    args = parse_args(argv)
    try:
        return execute_benchmarks(args, repo_root)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
