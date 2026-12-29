"""Run the Windows A1 T13/T38 matrix and preserve all invocation evidence."""

import argparse
import dataclasses
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import psutil

import run_benchmarks as bench


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("E01", "E02", "E03", "E04", "E17")
COUNTS = dict(zip(EXPERIMENTS, (26, 26, 26, 16, 17)))
WORKERS = [1, 2, 4, 6, 8, 10, 12, 16]
TIMEOUT = 120


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def case_key(case):
    return case.exp_id, case.variant, case.n, case.threads


def read_command(*args, env=None):
    return subprocess.check_output(args, cwd=ROOT, env=env, text=True, timeout=TIMEOUT).strip()


def make_command(case, env):
    cmd = bench.build_cli_command(ROOT, case, env)
    if case.variant == "mpi":
        # The reviewed CLI exposes Reduce timing in text mode.
        cmd.remove("--json")
        cmd.extend(["--threads", str(case.threads)])
    return cmd


def validate_payload(case, output, *, mpi_text=True):
    mpi = case.variant == "mpi"
    expected = dict(problem="A1-Dot", variant=case.variant, n=case.n, threads=case.threads,
                    schedule="mpi" if mpi else "static", chunk=0, reps=case.reps)
    if mpi and mpi_text:
        fields = dict(token.split("=", 1) for token in output.split())
        for name in ("n", "threads", "peak_rss_bytes"):
            fields[name] = int(fields[name])
        for name in (*bench.A1_FLOAT_FIELDS, "t_comm_ms"):
            if name != "t_io_ms":
                fields[name] = float(fields[name])
        payload = {**fields, "problem": "A1-Dot", "schedule": "mpi",
                   "chunk": 0, "reps": case.reps, "t_io_ms": 0.0}
    else:
        payload = json.loads(output)
    if any(type(payload[name]) is not type(value) or payload[name] != value
           for name, value in expected.items()):
        raise ValueError(f"CLI payload disagrees with configuration {expected}")
    if any(type(payload[name]) not in (int, float) or not math.isfinite(payload[name])
           for name in bench.A1_FLOAT_FIELDS):
        raise ValueError("Nonfinite or nonnumeric metric")
    if not bench._a1_accuracy_ok(payload["rel_error"]) or payload["ref_value"] <= 0:
        raise ValueError(f"Accuracy check failed: {payload}")
    init, compute, total = (payload[f"t_{part}_ms"] for part in ("init", "compute", "total"))
    if min(init, compute, total) <= 0 or not math.isclose(
        init + compute, total, rel_tol=2e-5 if mpi else 0, abs_tol=2e-6
    ):
        raise ValueError("Invalid init, compute or total timing")
    if payload["t_io_ms"] != 0 or not math.isclose(
        payload["bandwidth_gbps"], 16 * case.n / (compute * 1e6), rel_tol=2e-5
    ):
        raise ValueError("Invalid I/O time or bandwidth")
    rss = payload["peak_rss_bytes"]
    if type(rss) is not int or rss <= 0:
        raise ValueError("Invalid peak RSS")
    if mpi and not 0 <= payload["t_comm_ms"] <= compute:
        raise ValueError("Invalid Reduce timing")
    return payload


def execute(case, env, run_idx, evidence, *, command=make_command, validate=validate_payload):
    cmd = command(case, env)
    started_at = bench.utc_now_iso()
    available_before = psutil.virtual_memory().available
    start = time.perf_counter()
    record = dict(case=dataclasses.asdict(case), run_idx=run_idx, command=cmd,
                  started_at_utc=started_at, available_ram_before=available_before)
    try:
        result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                                encoding="utf-8", errors="replace", timeout=TIMEOUT)
        record["wall_seconds"] = time.perf_counter() - start
        record.update(stdout=result.stdout, stderr=result.stderr, returncode=result.returncode)
        if result.returncode:
            record["status"] = f"EXIT_{result.returncode}"
        elif result.stderr.strip():
            record.update(status="INVALID", reason="Unexpected stderr from benchmark")
        else:
            try:
                record.update(payload=validate(case, result.stdout), status="OK")
            except (KeyError, TypeError, ValueError) as exc:
                record.update(status="INVALID", reason=str(exc))
    except subprocess.TimeoutExpired as exc:
        record.update(status="TIMEOUT", reason=str(exc),
                      stdout=(exc.stdout or b"").decode("utf-8", errors="replace"),
                      stderr=(exc.stderr or b"").decode("utf-8", errors="replace"))
    except OSError as exc:
        record.update(status="LAUNCH_ERROR", reason=str(exc))
    record.setdefault("wall_seconds", time.perf_counter() - start)
    record["available_ram_after"] = psutil.virtual_memory().available
    evidence.write(json.dumps(record, allow_nan=False) + "\n")
    evidence.flush()
    return record


def check_workers(out, env):
    source = out / "openmp_team.cpp"
    exe = out / "openmp_team.exe"
    source.write_text("""#include <iostream>
#include <omp.h>
int main() {
    omp_set_dynamic(0);
    for (const int p : {1, 2, 4, 6, 8, 10, 12, 16}) {
        omp_set_num_threads(p);
        int team;
        #pragma omp parallel
        {
            #pragma omp single
            team = omp_get_num_threads();
        }
        std::cout << p << ' ' << team << '\\n';
    }
}
""", encoding="utf-8")
    subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-fopenmp",
                    str(source), "-o", str(exe)], cwd=ROOT, env=env, check=True, timeout=TIMEOUT)
    probe_env = {**env, "OMP_DISPLAY_ENV": "TRUE"}
    result = subprocess.run([str(exe)], cwd=ROOT, env=probe_env, text=True,
                            capture_output=True, check=True, timeout=TIMEOUT)
    teams = [tuple(map(int, line.split())) for line in result.stdout.splitlines()]
    if teams != [(p, p) for p in WORKERS] or "OMP_PROC_BIND = 'FALSE'" not in result.stderr:
        raise RuntimeError(f"OpenMP team or affinity check failed: {result}")
    return dict(teams=teams, runtime_display=result.stderr)


def save_summary(summary_dir, rows):
    summary = bench.build_a1_summary(rows)
    measured = defaultdict(list)
    for row in rows:
        if row["is_warmup"] == "0":
            measured[tuple(row[k] for k in ("exp_id", "variant", "n", "threads"))].append(row)
    lookup = {(s["exp_id"], s["variant"], s["n"], s["threads"]): s for s in summary}
    for key, row in lookup.items():
        exp, variant, n, p = key
        trials = measured[key]
        compute = float(row["t_compute_median_ms"])
        baseline = lookup[("E03" if exp == "E04" else exp, "seq", n, "1")]
        speedup = float(baseline["t_compute_median_ms"]) / compute
        row.update(baseline_exp_id=baseline["exp_id"], speedup_vs_seq_median=speedup,
                   efficiency_vs_seq_median=speedup / int(p), efficiency_pct=100 * speedup / int(p),
                   max_rel_error=max(float(trial["rel_error"]) for trial in trials))
        for part in ("init", "total", "comm"):
            field = f"t_{part}_ms"
            values = [float(trial[field]) for trial in trials if trial[field] != ""]
            row[f"t_{part}_median_ms"] = statistics.median(values) if values else ""
        if exp == "E04" and variant == "omp_padded":
            fs = lookup[(exp, "omp_false_sharing", n, p)]
            row["false_sharing_over_padded"] = float(fs["t_compute_median_ms"]) / compute
    columns = [*bench.A1_SUMMARY_COLUMNS, "baseline_exp_id", "efficiency_pct", "max_rel_error",
               "t_init_median_ms", "t_total_median_ms", "t_comm_median_ms", "false_sharing_over_padded"]
    bench.write_csv_rows(summary_dir / "a1_summary.csv", columns, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--omp-env", required=True, choices=["inherit"])
    parser.add_argument("--reviewed-commit", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    env = bench.ensure_runtime_env()
    if (env.get("OMP_PROC_BIND") != "false" or any(v in env for v in
            ("OMP_PLACES", "GOMP_CPU_AFFINITY", "OMP_THREAD_LIMIT", "OMP_DISPLAY_ENV", "OMP_DISPLAY_AFFINITY"))):
        raise ValueError("Expected unpinned T10 environment without thread limits or diagnostics")
    commit = read_command("git", "rev-parse", "HEAD")
    if commit != args.reviewed_commit or read_command(
        "git", "diff", "--name-only", "HEAD", "--", "src", "Makefile"
    ):
        raise RuntimeError("The kernel/build sources do not match the reviewed commit")
    memory = psutil.virtual_memory()
    battery = psutil.sensors_battery()
    if battery and not battery.power_plugged:
        raise RuntimeError("README requires AC power for the official benchmark")
    # Reserve headroom for the OS and normal changes in background usage.
    n_large = 100_000_000 if memory.available >= 3_200_000_000 else 50_000_000
    if memory.available < 1_600_000_000 or shutil.disk_usage(ROOT).free < 100_000_000:
        raise RuntimeError("Insufficient RAM or disk headroom for the matrix")
    cases = bench.build_experiments(EXPERIMENTS, p_opt=10, threads_list=WORKERS)
    cases = [dataclasses.replace(c, n=n_large) if c.exp_id in ("E03", "E04") else c for c in cases]
    if Counter(c.exp_id for c in cases) != COUNTS or len({case_key(c) for c in cases}) != 111:
        raise RuntimeError("Invalid A1 experiment matrix")
    bench.validate_prerequisites(ROOT, cases, env)
    plan = [dict(case=dataclasses.asdict(c), command=make_command(c, env), warmup=1, runs=7) for c in cases]
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "matrix.json", plan)
    print(f"Dry run: {dict(COUNTS)}, {len(plan)} configurations, 111 warmups, 777 measurements, N_large={n_large}", flush=True)
    if args.dry_run:
        return

    started = time.perf_counter()
    raw_dir = out / "raw"
    raw_dir.mkdir()
    summary_dir = out / "summary"
    summary_dir.mkdir()
    metadata = bench.collect_machine_metadata(ROOT, "a1_i7_13620h", env)
    mpiexec = bench.find_mpiexec(env)
    mpi_version = read_command("powershell", "-NoProfile", "-Command",
                               "(Get-Item (Get-Command mpiexec.exe).Source).VersionInfo.FileVersion", env=env)
    binaries = sorted({bench.resolve_binary_path(ROOT, c.problem, c.variant) for c in cases})
    metadata.update(git_commit=commit, git_branch=read_command("git", "branch", "--show-current"),
                    git_status=read_command("git", "status", "--short", "--untracked-files=normal"),
                    physical_cores=psutil.cpu_count(logical=False), logical_threads=psutil.cpu_count(),
                    cpu_model=read_command("powershell", "-NoProfile", "-Command",
                        "(Get-ItemProperty 'HKLM:\\HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0').ProcessorNameString"),
                    os=platform.platform(), ram_gb=round(memory.total / 1024**3, 2),
                    memory_before=memory._asdict(), disk_before=shutil.disk_usage(ROOT)._asdict(),
                    swap_before=psutil.swap_memory()._asdict(), power_ac=battery.power_plugged if battery else None,
                    power_scheme=read_command("powercfg", "/getactivescheme"),
                    mpiexec=mpiexec, mpi_runtime_version=mpi_version,
                    mpi_affinity="MS-MPI defaults; no explicit -affinity",
                    binary_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in binaries},
                    omp_env_mode=args.omp_env, omp_proc_bind="false", omp_places=None,
                    gomp_cpu_affinity=None, n_large=n_large,
                    n_large_reason=f"Available RAM {memory.available} bytes; 100M requires 1.6 GB for vectors and 3.2 GB headroom threshold",
                    openmp_probe=check_workers(out, env))
    write_json(raw_dir / "machine_a1_i7_13620h.json", metadata)

    lookup = {case_key(c): c for c in cases}
    pilots = [lookup[k] for k in (("E01", "seq", 1_000_000, 1),
              ("E03", "seq_simd", n_large, 1), ("E03", "omp_false_sharing", n_large, 16),
              ("E03", "omp_padded", n_large, 16), ("E17", "mpi", 10_000_000, 16))]
    with (out / "pilot.jsonl").open("w", encoding="utf-8") as evidence:
        for case in pilots:
            result = execute(case, env, 0, evidence)
            if result["status"] != "OK":
                raise RuntimeError(f"Pilot failed for {case_key(case)} ({result['status']})")
            print(f"Pilot {case_key(case)} {result['wall_seconds']:.3f}s", flush=True)
    print("All pilots passed. Starting official measurements.", flush=True)

    rows = []
    attempts = Counter()
    with (raw_dir / "a1_attempts.jsonl").open("w", encoding="utf-8") as evidence:
        for case in cases:
            for run_idx in range(8):
                for _ in range(3):
                    if psutil.virtual_memory().available < 24 * case.n:
                        raise RuntimeError(f"RAM headroom fell below the threshold at {case_key(case)}")
                    result = execute(case, env, run_idx, evidence)
                    attempts[result["status"]] += 1
                    if result["status"] == "OK":
                        break
                    print(f"{case_key(case)} run={run_idx} {result['status']}", flush=True)
                    if result["status"] == "INVALID":
                        raise RuntimeError("Measurement validity check failed; see attempt log")
                    if result["status"] == "TIMEOUT" and any(
                        proc.info["name"] in ("mpiexec.exe", "dot_mpi_cli.exe", "dot_cli.exe")
                        for proc in psutil.process_iter(["name"])
                    ):
                        raise RuntimeError("Benchmark processes still running after timeout")
                else:
                    raise RuntimeError(f"Retry limit reached for {case_key(case)} run={run_idx}")
                payload = result["payload"]
                _, bind, places = bench.build_child_env(case.variant, args.omp_env, env)
                row = bench.make_a1_row(case, metadata["machine_id"], bind, places, run_idx,
                                        int(run_idx == 0), "OK", payload, commit, metadata["compiler"],
                                        metadata["flags_by_target"][bench.variant_to_target(case.variant)],
                                        result["started_at_utc"])
                row["t_comm_ms"] = payload.get("t_comm_ms", "")
                rows.append(row)
            exp = case.exp_id
            exp_rows = [row for row in rows if row["exp_id"] == exp]
            if len(exp_rows) == COUNTS[exp] * 8:
                bench.write_csv_rows(raw_dir / "a1_dot_runs.csv", [*bench.A1_RAW_COLUMNS, "t_comm_ms"], rows)
                save_summary(summary_dir, rows)
                print(f"{exp} complete: {COUNTS[exp]} configurations, {COUNTS[exp] * 7} measured runs", flush=True)

    actual = Counter((r["exp_id"], r["variant"], int(r["n"]), int(r["threads"]), int(r["run_idx"]))
                     for r in rows)
    expected = Counter((*case_key(case), run_idx) for case in cases for run_idx in range(8))
    if actual != expected:
        raise RuntimeError("Missing or duplicate measurements")
    write_json(out / "quality.json", dict(configurations=COUNTS, official_attempts=dict(attempts),
               warmups=111, measured=777, elapsed_seconds=time.perf_counter() - started,
               max_rel_error=max(float(r["rel_error"]) for r in rows if r["is_warmup"] == "0"),
               memory_after=psutil.virtual_memory()._asdict(), swap_after=psutil.swap_memory()._asdict()))


if __name__ == "__main__":
    main()
