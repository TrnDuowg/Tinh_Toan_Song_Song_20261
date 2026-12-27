"""Run the three-size MS-MPI/OpenMP matrix on the Windows A1 machine."""

import argparse
import dataclasses
import functools
import hashlib
import os
import shutil
import statistics
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import psutil

import run_a1_official as official
import run_benchmarks as bench


ROOT = official.ROOT
SIZES = (1_000_000, 10_000_000, 100_000_000)
VARIANTS = ("seq", "omp_reduction", "mpi")
WORKERS = tuple(official.WORKERS)
WARMUPS, RUNS = 1, 7
ATTEMPTS = WARMUPS + RUNS
VALIDATE = functools.partial(official.validate_payload, mpi_text=False)
RAW_COLUMNS = [*bench.A1_RAW_COLUMNS, "t_comm_ms", "wall_seconds", "verification_status"]
BUILD = ["mingw32-make", "-B", "bin/seq/dot_cli.exe", "bin/omp/dot_cli.exe",
         "bin/mpi/dot_mpi_cli.exe"]


def matrix():
    return [bench.BenchCase("A1-Dot", "E17", variant, threads=p, n=n,
                            reps=10 if n == SIZES[0] else 1, warmup=WARMUPS, runs=RUNS)
            for n in SIZES for variant in VARIANTS for p in ((1,) if variant == "seq" else WORKERS)]


def command(case, env):
    cmd = bench.build_cli_command(ROOT, case, env)
    if case.variant == "mpi":
        cmd.extend(["--threads", str(case.threads)])
    return cmd


def require_resources(n, *, check_disk=False):
    battery = psutil.sensors_battery()
    if battery is None or not battery.power_plugged:
        raise RuntimeError("AC power could not be confirmed")
    # 16N bytes for two double vectors across the ranks. MPI verification
    # regenerates terms on rank 0 with scalar state. Reserve room for runtimes and Windows.
    required = max(1_600_000_000, 32 * n)
    available = psutil.virtual_memory().available
    if available < required:
        raise RuntimeError(f"N={n}: requires {required} bytes of available physical RAM, found {available}")
    if check_disk and shutil.disk_usage(ROOT).free < 100_000_000:
        raise RuntimeError("Insufficient disk space")


def build_and_describe(out, cases, env, status, *, build=BUILD, logs=None, probe_dir=None,
                       metadata_file="machine.json"):
    logs = out if logs is None else logs
    probe_dir = out if probe_dir is None else probe_dir
    with (logs / "build.log").open("w", encoding="utf-8") as log:
        subprocess.run(build, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=official.TIMEOUT)
    bench.validate_prerequisites(ROOT, cases, env)
    metadata = bench.collect_machine_metadata(ROOT, "a1_i7_13620h", env)
    read = official.read_command
    powershell = ("powershell", "-NoProfile", "-Command")
    mpi = bench.find_mpiexec(env)
    mpi_version = read(*powershell, "(Get-Item (Get-Command mpiexec.exe).Source).VersionInfo.FileVersion",
                       env=env)
    binaries = sorted({bench.resolve_binary_path(ROOT, case.problem, case.variant) for case in cases})
    metadata.update(
        cpu_model=read(*powershell,
                       "(Get-ItemProperty 'HKLM:\\HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0').ProcessorNameString"),
        os_build=read(*powershell, "[System.Environment]::OSVersion.Version.ToString()"),
        physical_cores=psutil.cpu_count(logical=False), logical_threads=psutil.cpu_count(),
        git_branch=read("git", "branch", "--show-current"), git_status_before=status,
        a1_output_source_diff=read("git", "diff", "HEAD", "--", "src/dot/dot_cli_output.hpp",
                                   "src/dot/main_dot_mpi.cpp"),
        build_command=build, compiler_path=shutil.which("g++", path=env["PATH"]),
        make_version=read("mingw32-make", "--version", env=env).splitlines()[0],
        mpiexec=mpi, mpi_runtime_version=mpi_version,
        mpi_affinity="MS-MPI defaults",
        memory_before=psutil.virtual_memory()._asdict(), disk_before=shutil.disk_usage(ROOT)._asdict(),
        pagefile_before=psutil.swap_memory()._asdict(), power_ac=True,
        power_scheme=read("powercfg", "/getactivescheme"),
        binary_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in binaries},
        omp_env_mode="inherit", omp_proc_bind="false", omp_places=None, gomp_cpu_affinity=None,
        openmp_probe=official.check_workers(probe_dir, env),
        runtime_env={k: v for k, v in env.items() if k.startswith(("OMP_", "GOMP_", "MSMPI_", "TTSS_A1_"))},
        seed=None, generator="Deterministic dot::gen_a(i) and dot::gen_b(i) in src/dot/dot_common.hpp",
        memory_budget="16*N vector bytes; scalar verification state; available RAM >= max(1.6 GB, 32*N)",
        timing={
            "compute": "Mean over reps; MPI includes MPI_Reduce",
            "total": "One initialization + mean compute; verification and process startup excluded",
            "comm": "Mean wall time inside MPI_Reduce on rank 0, including wait",
            "wall": "Entire subprocess invocation including startup, verification and teardown",
            "peak_rss": "MPI sums rank-local peaks (possibly at different instants); other variants use one process",
        },
    )
    official.write_json(out / metadata_file, metadata)
    if ("i7-13620H" not in metadata["cpu_model"] or metadata["physical_cores"] != 10
            or metadata["logical_threads"] != 16 or not metadata["os"].startswith("Windows-11")):
        raise RuntimeError("The current host does not match the Windows A1 machine")
    return metadata


def execute(case, env, index, evidence, references):
    require_resources(case.n)
    result = official.execute(case, env, index, evidence, command=command, validate=VALIDATE)
    if result["status"] != "OK":
        raise RuntimeError(f"{case.variant} N={case.n} p={case.threads} run={index}: "
                           f"{result['status']}. See invocation log.")
    ref = result["payload"]["ref_value"]
    if ref != references.setdefault(case.n, ref):
        raise RuntimeError(f"Reference values disagree for N={case.n}. See invocation log.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    suffix = f"dry_{timestamp}" if args.dry_run else timestamp
    out = ROOT / "results" / f"a1_mpi_extended_{suffix}"
    status = official.read_command("git", "status", "--short")
    env = bench.ensure_runtime_env(os.environ)
    for name in tuple(env):
        if name.upper().startswith(("OMP_", "GOMP_")):
            del env[name]
    env.update(OMP_PROC_BIND="false", TTSS_A1_FULL_PRECISION_JSON="1")
    cases = matrix()
    out.mkdir()
    official.write_json(out / "matrix.json", [
        dict(case=dataclasses.asdict(case), command=command(case, env), warmup=WARMUPS, runs=RUNS)
        for case in cases
    ])
    print(f"{out}\nMatrix: {len(cases)} configurations, {len(cases)*WARMUPS} warmups, "
          f"{len(cases)*RUNS} measurements", flush=True)
    if args.dry_run:
        return
    rows = []
    references = {}
    start = time.perf_counter()
    quality = {"status": "FAILED", "expected_configurations": len(cases),
               "started_at_utc": bench.utc_now_iso(), "rel_error_limit": bench.A1_REL_ERROR_LIMIT}
    try:
        require_resources(max(SIZES), check_disk=True)
        meta = build_and_describe(out, cases, env, status)
        lookup = {(c.n, c.variant, c.threads): c for c in cases}
        pilots = [lookup[n, v, p] for n, v, p in
                  [(n, "seq", 1) for n in SIZES] +
                  [(SIZES[0], "mpi", 16), (SIZES[1], "mpi", 16),
                   (SIZES[2], "mpi", 16), (SIZES[2], "omp_reduction", 16)]]
        # Exercise remainder on 16 ranks with an independent sequential reference.
        pilots.extend(dataclasses.replace(lookup[SIZES[0], v, p], n=17)
                      for v, p in (("seq", 1), ("mpi", 16)))
        with (out / "pilot.jsonl").open("w", encoding="utf-8") as evidence:
            for case in pilots:
                result = execute(case, env, 0, evidence, references)
                payload = result["payload"]
                if case.n == SIZES[0] and case.variant == "mpi":
                    # Compare the timed span to Windows QPC's advertised resolution.
                    tick_ms = time.get_clock_info("perf_counter").resolution * 1000
                    span_ticks = case.reps * payload["t_compute_ms"] / tick_ms
                    quality["small_mpi_pilot_span_timer_ticks"] = span_ticks
                    if span_ticks < 100 or not 0 < payload["t_comm_ms"]:
                        raise RuntimeError("Small MPI pilot has insufficient timer signal")
                print(f"Pilot N={case.n} {case.variant} p={case.threads}: "
                      f"{payload['t_compute_ms']:.6g} ms, RSS {payload['peak_rss_bytes']:,} B", flush=True)
        with (out / "attempts.jsonl").open("w", encoding="utf-8") as evidence:
            for case in cases:
                for index in range(ATTEMPTS):
                    result = execute(case, env, index, evidence, references)
                    payload = result["payload"]
                    mpi = case.variant == "mpi"
                    row = bench.make_a1_row(
                        case, meta["machine_id"], "mpi" if mpi else "false", "mpi" if mpi else "unset",
                        index, int(index < WARMUPS), "OK", payload, meta["git_commit"], meta["compiler"],
                        meta["flags_by_target"][bench.variant_to_target(case.variant)], result["started_at_utc"])
                    row.update(t_comm_ms=payload.get("t_comm_ms", ""), wall_seconds=result["wall_seconds"],
                               verification_status="PASS")
                    rows.append(row)
                compute = statistics.median(float(r["t_compute_ms"]) for r in rows[-RUNS:])
                print(f"{len(rows)//ATTEMPTS}/{len(cases)} N={case.n} {case.variant} p={case.threads}: "
                      f"{compute:.6g} ms", flush=True)
        quality["status"] = "OK"
    except (Exception, KeyboardInterrupt) as exc:
        quality["reason"] = repr(exc)
        raise
    finally:
        bench.write_csv_rows(out / "raw.csv", RAW_COLUMNS, rows)
        counts = Counter(r["is_warmup"] for r in rows)
        quality.update(warmups=counts["1"], measured=counts["0"],
                       configurations_completed=len(rows) // ATTEMPTS,
                       max_rel_error=max((float(r["rel_error"]) for r in rows), default=None),
                       references={n: references[n] for n in SIZES if n in references},
                       elapsed_seconds=time.perf_counter() - start, finished_at_utc=bench.utc_now_iso(),
                       memory_after=psutil.virtual_memory()._asdict(), pagefile_after=psutil.swap_memory()._asdict())
        official.write_json(out / "quality.json", quality)


if __name__ == "__main__":
    main()
