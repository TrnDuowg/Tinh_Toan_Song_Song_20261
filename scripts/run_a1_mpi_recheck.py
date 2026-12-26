"""Recheck the N=10^6 MPI efficiency using the original A1 binaries."""

import csv
import dataclasses
import hashlib
import json
import os
import platform
import random
import shutil
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime

import psutil

import run_a1_mpi_extended as extended
import run_a1_official as official
import run_benchmarks as bench
from summarize_a1 import timing_stats


ROOT = extended.ROOT
PREVIOUS = ROOT / "results/a1_mpi_extended_20261223_183911_461111"
N = 1_000_000
RUNS = 21
ORDER_SEED = 20261223
BOOTSTRAP_SEED = 11002
BOOTSTRAPS = 20_000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def order(cases):
    rng = random.Random(ORDER_SEED)
    rounds = [rng.sample(cases, len(cases))]
    # A randomized Latin square assigns each configuration to each slot once
    # in the first 17 measured rounds, while varying adjacent configurations.
    for start in range(0, RUNS, len(cases)):
        base = rng.sample(cases, len(cases))
        slots = rng.sample(range(len(cases)), len(cases))
        shifts = rng.sample(range(len(cases)), min(len(cases), RUNS - start))
        rounds.extend([base[(slot + shift) % len(cases)] for slot in slots] for shift in shifts)
    return rounds


def preflight(cases, old):
    read = official.read_command
    env = bench.ensure_runtime_env(os.environ)
    for name in tuple(env):
        if name.upper().startswith(("OMP_", "GOMP_", "MSMPI_", "TTSS_A1_")):
            del env[name]
    env.update(old["runtime_env"])
    extended.require_resources(N, check_disk=True)
    bench.validate_prerequisites(ROOT, cases, env)
    head = read("git", "rev-parse", "HEAD")
    original_base = old["git_commit"].removesuffix("-dirty")
    original_diff = read("git", "diff", original_base, "HEAD", "--", "src", "Makefile")
    if original_diff != old["a1_output_source_diff"] or read(
        "git", "diff", "HEAD", "--", "src", "Makefile"
    ):
        raise RuntimeError("Current A1 source differs from the original base and recorded patch")
    compiler, openmp = bench.probe_compiler_and_openmp(env)
    powershell = ("powershell", "-NoProfile", "-Command")
    current = dict(
        os=platform.platform(),
        cpu_model=read(*powershell,
                       "(Get-ItemProperty 'HKLM:\\HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0').ProcessorNameString"),
        physical_cores=psutil.cpu_count(logical=False), logical_threads=psutil.cpu_count(),
        compiler=compiler, openmp_macro=openmp, python_version=platform.python_version(),
        compiler_path=shutil.which("g++", path=env["PATH"]),
        flags_by_target=bench.parse_makefile_flags(ROOT / "Makefile"),
        mpiexec=bench.find_mpiexec(env),
        mpi_runtime_version=read(*powershell,
                                 "(Get-Item (Get-Command mpiexec.exe).Source).VersionInfo.FileVersion",
                                 env=env),
        power_scheme=read("powercfg", "/getactivescheme"),
        binary_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                       for name in old["binary_sha256"]},
    )
    mismatches = [k for k, value in current.items() if value != old[k]]
    if mismatches:
        raise RuntimeError(f"Original environment mismatch: {mismatches}")
    previous_plan = {(r["case"]["variant"], r["case"]["threads"]): r["command"]
                     for r in read_json(PREVIOUS / "matrix.json") if r["case"]["n"] == N}
    if {(c.variant, c.threads): extended.command(c, env) for c in cases} != previous_plan:
        raise RuntimeError("A1 commands differ from the original run")
    current.update(machine_id=old["machine_id"], git_head=head, original_git_commit=old["git_commit"],
                   git_status_before=read("git", "status", "--short"), runtime_env=old["runtime_env"],
                   power_ac=True, memory_before=psutil.virtual_memory()._asdict(),
                   generator=old["generator"], timing=old["timing"], binaries_reused=True)
    return env, current


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["is_warmup"] == "0":
            groups[row["variant"], int(row["threads"])].append(float(row["t_compute_ms"]))
    previous = {}
    with (PREVIOUS / "summary.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if int(row["n"]) == N:
                previous[row["variant"], int(row["p"])] = row

    summary = []
    seq = statistics.median(groups["seq", 1])
    for variant, p in previous:
        stats = timing_stats(groups[variant, p])
        speedup_seq = seq / stats["median"]
        speedup_self = statistics.median(groups[variant, 1]) / stats["median"]
        summary.append(dict(n=N, variant=variant, p=p, reps=10, runs=RUNS,
                            **{f"compute_{k}_ms": v for k, v in stats.items()},
                            s_seq=speedup_seq, e_seq=speedup_seq / p,
                            s_self=speedup_self, e_self=speedup_self / p))
    comparison = []
    for row in summary:
        old = previous[row["variant"], row["p"]]
        pairs = dict(compute_median_ms="t_compute_median_ms", compute_q1_ms="t_compute_q1_ms",
                     compute_q3_ms="t_compute_q3_ms", compute_iqr_ms="t_compute_iqr_ms",
                     s_seq="s_seq", e_seq="e_seq", s_self="s_self", e_self="e_self")
        comparison.append(dict(n=N, variant=row["variant"], p=row["p"],
                               **{f"{key}_{stage}": value for key, field in pairs.items()
                                  for stage, value in (("previous", float(old[field])), ("recheck", row[key]))}))
    return groups, summary, comparison


def superlinear(groups):
    paired = [dict(round=i, seq_ms=seq, mpi_1_ms=mpi_1, mpi_2_ms=mpi_2,
                   s_seq=seq / mpi_2, s_self=mpi_1 / mpi_2)
              for i, (seq, mpi_1, mpi_2) in enumerate(
                  zip(groups["seq", 1], groups["mpi", 1], groups["mpi", 2]), start=1)]
    rng = random.Random(BOOTSTRAP_SEED)
    ratios = {"s_seq": [], "s_self": []}
    for _ in range(BOOTSTRAPS):
        draw = rng.choices(paired, k=RUNS)
        parallel = statistics.median(row["mpi_2_ms"] for row in draw)
        ratios["s_seq"].append(statistics.median(row["seq_ms"] for row in draw) / parallel)
        ratios["s_self"].append(statistics.median(row["mpi_1_ms"] for row in draw) / parallel)
    result = dict(method="Paired round bootstrap, percentile intervals for ratio of medians",
                  bootstrap_draws=BOOTSTRAPS, bootstrap_seed=BOOTSTRAP_SEED)
    for key, values in ratios.items():
        values.sort()
        result[key] = dict(rounds_over_2=sum(row[key] > 2 for row in paired),
                           rounds_equal_2=sum(row[key] == 2 for row in paired),
                           paired_median=statistics.median(row[key] for row in paired),
                           ci95=[bench.percentile_linear(values, q) for q in (0.025, 0.975)])
    return paired, result


def main():
    old = read_json(PREVIOUS / "machine.json")
    cases = [dataclasses.replace(c, runs=RUNS) for c in extended.matrix() if c.n == N]
    env, meta = preflight(cases, old)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT / "results" / f"a1_mpi_recheck_n1m_{timestamp}"
    out.mkdir()
    meta["openmp_probe"] = official.check_workers(out, env)
    meta["order_seed"] = ORDER_SEED
    official.write_json(out / "machine.json", meta)
    rounds = order(cases)
    official.write_json(out / "matrix.json", [
        [dict(case=dataclasses.asdict(c), command=extended.command(c, env)) for c in block]
        for block in rounds])
    print(f"{out}\n{len(cases)} configurations, {RUNS} interleaved measured rounds", flush=True)

    cols = [*extended.RAW_COLUMNS, "round_position"]
    refs = {N: read_json(PREVIOUS / "quality.json")["references"][str(N)]}
    quality = dict(status="FAILED", started_at_utc=bench.utc_now_iso(), reference=refs[N])
    rows = []
    start = time.perf_counter()
    try:
        with (out / "attempts.jsonl").open("w", encoding="utf-8") as evidence, \
                (out / "raw.csv").open("w", encoding="utf-8", newline="") as raw:
            writer = csv.DictWriter(raw, fieldnames=cols)
            writer.writeheader()
            for index, block in enumerate(rounds):
                for position, case in enumerate(block, start=1):
                    record = extended.execute(case, env, index, evidence, refs)
                    payload = record["payload"]
                    mpi = case.variant == "mpi"
                    row = bench.make_a1_row(
                        case, meta["machine_id"], "mpi" if mpi else "false", "mpi" if mpi else "unset",
                        index, int(index == 0), "OK", payload, meta["git_head"], meta["compiler"],
                        meta["flags_by_target"][bench.variant_to_target(case.variant)], record["started_at_utc"])
                    row.update(t_comm_ms=payload.get("t_comm_ms", ""), wall_seconds=record["wall_seconds"],
                               verification_status="PASS", round_position=position)
                    writer.writerow(row)
                    raw.flush()
                    rows.append(row)
                print(f"Round {index}/{RUNS} complete", flush=True)
        counts = Counter((r["variant"], int(r["threads"]), int(r["run_idx"])) for r in rows)
        if counts != Counter((c.variant, c.threads, i) for c in cases for i in range(RUNS + 1)):
            raise ValueError("Missing or duplicate trials")
        groups, summary, comparison = summarize(rows)
        paired, analysis = superlinear(groups)
        for name, data in (("summary", summary), ("comparison", comparison), ("paired_mpi_p2", paired)):
            bench.write_csv_rows(out / f"{name}.csv", list(data[0]), data)
        official.write_json(out / "superlinear.json", analysis)
        quality["status"] = "OK"
    except (Exception, KeyboardInterrupt) as exc:
        quality["reason"] = repr(exc)
        raise
    finally:
        warmups = sum(r["is_warmup"] == "1" for r in rows)
        quality.update(configurations=len(cases), warmups=warmups, measured=len(rows) - warmups,
                       max_rel_error=max((float(r["rel_error"]) for r in rows), default=None),
                       elapsed_seconds=time.perf_counter() - start, finished_at_utc=bench.utc_now_iso())
        official.write_json(out / "quality.json", quality)


if __name__ == "__main__":
    main()
