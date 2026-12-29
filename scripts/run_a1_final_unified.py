"""Measure the complete A1 matrix on the Windows i7-13620H host."""

import argparse
import csv
import hashlib
import os
import random
import subprocess
import tempfile
import time
from dataclasses import asdict
from datetime import datetime

import psutil

import run_a1_mpi_extended as extended
import run_a1_official as official
import run_benchmarks as bench
from summarize_a1 import VARIANTS


ROOT = official.ROOT
SIZES, WORKERS = extended.SIZES, extended.WORKERS
RUNS, SEED = 7, 20261226
BUILD = [*extended.BUILD, "bin/seq_simd/dot_cli.exe"]
COLUMNS = [*extended.RAW_COLUMNS, "round_position"]


def matrix(runs=RUNS):
    return [
        bench.BenchCase("A1-Dot", "A1", variant, threads=p, n=n, verify=1,
                        reps=10 if n == SIZES[0] else 1, warmup=1, runs=runs)
        for n in SIZES for variant in VARIANTS
        for p in ((1,) if variant in ("seq", "seq_simd") else WORKERS)
    ]


def schedule(cases, runs=RUNS):
    rng = random.Random(SEED)
    return [rng.sample(cases, len(cases)) for _ in range(runs + 1)]


def runtime_env():
    env = bench.ensure_runtime_env(os.environ)
    for name in tuple(env):
        if name.upper().startswith(("OMP_", "GOMP_", "MSMPI_", "TTSS_A1_")):
            del env[name]
    env.update(OMP_PROC_BIND="false", TTSS_A1_FULL_PRECISION_JSON="1")
    return env


def require_resources(n):
    battery = psutil.sensors_battery()
    if battery is None or not battery.power_plugged:
        raise RuntimeError("AC power could not be confirmed")
    # Allow 800 MB beyond both vectors for the OS and MPI processes.
    required = 16 * n + 800_000_000
    if psutil.virtual_memory().available < required:
        raise RuntimeError(f"N={n}: available RAM fell below {required:,} bytes")


def probe_clock(work, env):
    source, exe = work / "clock.cpp", work / "clock.exe"
    source.write_text(
        '#include "common/timer.hpp"\n#include <iostream>\n#include <limits>\n'
        'int main() {\n'
        '    double smallest = 1000.0;\n'
        '    for (int i = 0; i < 100000; ++i) {\n'
        '        const auto start = timer::now();\n'
        '        const double delta = timer::elapsed_ms(start, timer::now());\n'
        '        if (delta > 0 && delta < smallest) smallest = delta;\n'
        '    }\n'
        '    std::cout << smallest << " " << std::numeric_limits<long double>::digits;\n'
        '}\n', encoding="utf-8")
    subprocess.run(["g++", "-std=c++17", "-O3", "-Isrc", str(source), "-o", str(exe)],
                   cwd=ROOT, env=env, check=True, timeout=official.TIMEOUT)
    tick, digits = official.read_command(str(exe), env=env).split()
    if int(digits) <= 53 or not 0 < float(tick) < 1:
        raise RuntimeError("Clock or long-double precision check failed")
    return dict(clock="std::chrono::steady_clock", observed_min_delta_ms=float(tick),
                long_double_mantissa_bits=int(digits),
                wall_resolution_seconds=time.get_clock_info("perf_counter").resolution)


def make_row(case, index, position, record, meta):
    payload = record["payload"]
    mpi = case.variant == "mpi"
    row = bench.make_a1_row(
        case, meta["machine_id"], "mpi" if mpi else "false", "mpi" if mpi else "unset",
        index, int(index == 0), "OK", payload, meta["git_commit"], meta["compiler"],
        meta["flags_by_target"][bench.variant_to_target(case.variant)], record["started_at_utc"])
    return dict(row, t_comm_ms=payload.get("t_comm_ms", ""), wall_seconds=record["wall_seconds"],
                verification_status="PASS", round_position=position)


def run(out, args):
    env = runtime_env()
    cases = matrix()
    rounds = schedule(cases)
    planned = [[dict(case=asdict(case), command=extended.command(case, env))
                for case in block] for block in rounds]
    official.write_json(out / "matrix.json", planned)
    if args.dry_run:
        return

    quality = dict(status="FAILED", started_at_utc=bench.utc_now_iso(), pilot=0, warmups=0,
                   measured=0, configurations=0, rel_error_limit=bench.A1_REL_ERROR_LIMIT)
    refs = {}
    start = time.perf_counter()
    logs = out / "logs"
    logs.mkdir()
    try:
        require_resources(max(SIZES))
        status = official.read_command("git", "status", "--short")
        (ROOT / "build").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="a1_probe_", dir=ROOT / "build") as work:
            from pathlib import Path
            work = Path(work)
            meta = extended.build_and_describe(out, cases, env, status, build=BUILD, logs=logs,
                                               probe_dir=work, metadata_file="metadata.json")
            meta["clock_probe"] = probe_clock(work, env)
            (logs / "openmp_team.cpp").write_bytes((work / "openmp_team.cpp").read_bytes())
            (logs / "clock.cpp").write_bytes((work / "clock.cpp").read_bytes())
        meta.update(runs_per_configuration=RUNS, order_seed=SEED,
                    order_algorithm="independent shuffle of all configurations per round",
                    launcher_cpu_affinity=psutil.Process().cpu_affinity(),
                    memory_budget="16*N bytes for both vectors plus 800 MB of available RAM",
                    memory_check="available physical RAM before each invocation",
                    power_status=psutil.sensors_battery()._asdict(),
                    git_head=official.read_command("git", "rev-parse", "HEAD"),
                    a1_source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                      for path in sorted((ROOT / "src" / "dot").iterdir()) if path.is_file()},
                    harness_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in sorted((ROOT / "scripts").glob("*a1*.py"))})
        meta["timing"]["wall"] = "Subprocess invocation through return, including verification and output capture"
        meta["timing"]["compute"] = (
            "Mean over reps; MPI takes the longest rank-local full compute interval divided by reps. "
            "This includes the MPI_SUM reductions, and excludes the starting barrier and timing reductions."
        )
        meta["timing"]["init"] = (
            "Allocation and input generation; MPI takes the maximum rank-local duration. "
            "Barriers and the allocation check are outside the measured phase."
        )
        official.write_json(out / "metadata.json", meta)
        min_ticks = float("inf")
        max_error = 0.0

        def execute(case, index, evidence):
            nonlocal min_ticks, max_error
            require_resources(case.n)
            record = official.execute(case, env, index, evidence, command=extended.command,
                                      validate=extended.VALIDATE)
            if record["status"] != "OK":
                raise RuntimeError(f"{case.variant} N={case.n} p={case.threads} round={index}: "
                                   f"{record['status']}. See {evidence.name}")
            payload = record["payload"]
            ref = payload["ref_value"]
            if ref != refs.setdefault(case.n, ref):
                raise RuntimeError(f"Reference mismatch for N={case.n}. See {evidence.name}")
            if 1000 * record["wall_seconds"] < payload["t_init_ms"] + case.reps * payload["t_compute_ms"]:
                raise RuntimeError(f"Measured phases exceed the subprocess duration. See {evidence.name}")
            ticks = case.reps * payload["t_compute_ms"] / meta["clock_probe"]["observed_min_delta_ms"]
            if ticks < 100:
                raise RuntimeError(f"Compute interval is too short for the observed clock granularity. See {evidence.name}")
            min_ticks = min(min_ticks, ticks)
            if index >= 0:
                max_error = max(max_error, payload["rel_error"])
            return record

        with (out / "pilot.jsonl").open("w", encoding="utf-8") as evidence:
            for case in random.Random(SEED + 1).sample(cases, len(cases)):
                execute(case, -1, evidence)
                quality["pilot"] += 1
        print("Pilot complete for all 102 configurations.", flush=True)
        quality["min_pilot_compute_clock_steps"] = min_ticks
        if args.pilot_only:
            quality["status"] = "PILOT_ONLY"
            return

        completed = set()
        with (out / "attempts.jsonl").open("w", encoding="utf-8") as evidence, \
                (out / "raw.csv").open("w", encoding="utf-8", newline="") as raw:
            writer = csv.DictWriter(raw, fieldnames=COLUMNS)
            writer.writeheader()
            for index, block in enumerate(rounds):
                for position, case in enumerate(block, start=1):
                    record = execute(case, index, evidence)
                    writer.writerow(make_row(case, index, position, record, meta))
                    raw.flush()
                    quality["warmups" if index == 0 else "measured"] += 1
                    completed.add((case.n, case.variant, case.threads))
                    quality["configurations"] = len(completed)
                print(f"Round {index}/{RUNS} complete", flush=True)
        quality["status"] = "MEASURED"
    except (Exception, KeyboardInterrupt) as exc:
        quality["reason"] = repr(exc)
        raise
    finally:
        quality.update(references=refs, elapsed_seconds=time.perf_counter() - start,
                       finished_at_utc=bench.utc_now_iso(), memory_after=psutil.virtual_memory()._asdict())
        if quality["warmups"]:
            quality["max_rel_error"] = max_error
        official.write_json(out / "quality.json", quality)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    prefix = "a1_final_7runs_dry" if args.dry_run else "a1_final_7runs"
    out = ROOT / "results" / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir()
    print(out, flush=True)
    run(out, args)


if __name__ == "__main__":
    main()
