"""Validate and summarize the official A1 matrix for T14."""

import json
import math
import statistics
from collections import Counter, defaultdict

import run_benchmarks as rb


SWEEP = ("E01", "E02", "E03")
EXPERIMENTS = (*SWEEP, "E04", "E17")
WORKERS = (1, 2, 4, 6, 8, 10, 12, 16)
OMP = ("omp_false_sharing", "omp_padded", "omp_reduction")
VARIANTS = ("seq", "seq_simd", *OMP, "mpi")
IDENTITY = ("exp_id", "variant", "n", "threads")
PHASES = ("init", "compute", "total", "comm")
STATS = ("median", "min", "q1", "q3", "max", "iqr", "std")


def key(row):
    return tuple(row[field] for field in IDENTITY)


def timing_stats(values):
    values = sorted(values)
    q1 = rb.percentile_linear(values, 0.25)
    q3 = rb.percentile_linear(values, 0.75)
    return dict(zip(STATS, (statistics.median(values), values[0], q1, q3,
                            values[-1], q3 - q1, statistics.stdev(values))))


def validate_run(row, case, metadata):
    mpi = case.variant == "mpi"
    expected = {
        "status": "OK", "git_commit": metadata["git_commit"],
        "machine_id": metadata["machine_id"], "compiler": metadata["compiler"],
        "flags": metadata["flags_by_target"][rb.variant_to_target(case.variant)],
        "schedule": "mpi" if mpi else "static", "chunk": "0", "reps": str(case.reps),
        "omp_proc_bind": "mpi" if mpi else "false", "omp_places": "mpi" if mpi else "unset",
    }
    if any(row[field] != value for field, value in expected.items()):
        raise ValueError(f"{key(row)}: run configuration differs from matrix or metadata")
    metrics = {field: float(row[field]) for field in rb.A1_FLOAT_FIELDS}
    if not all(math.isfinite(x) for x in metrics.values()):
        raise ValueError(f"{key(row)}: nonfinite metric")
    if not (0 <= metrics["rel_error"] < rb.A1_REL_ERROR_LIMIT and int(row["peak_rss_bytes"]) > 0):
        raise ValueError(f"{key(row)}: invalid error or RSS")
    init, compute, total = (metrics[f"t_{phase}_ms"] for phase in PHASES[:3])
    # MPI text mode emits six significant digits, JSON mode six decimal places.
    if (min(init, compute, total) <= 0 or metrics["t_io_ms"] != 0
            or not math.isclose(init + compute, total, rel_tol=2e-5 if mpi else 0, abs_tol=2e-6)
            or not math.isclose(metrics["bandwidth_gbps"], 16 * int(row["n"]) / (compute * 1e6),
                                rel_tol=2e-5)):
        raise ValueError(f"{key(row)}: inconsistent times or effective bandwidth")
    comm = row["t_comm_ms"]
    if (mpi and (not comm or not 0 <= float(comm) <= compute)) or (not mpi and comm):
        raise ValueError(f"{key(row)}: invalid MPI communication time")


def summarize(raw, metadata, quality):
    if (metadata["omp_env_mode"] != "inherit" or metadata["omp_proc_bind"] != "false"
            or metadata["omp_places"] is not None or metadata["gomp_cpu_affinity"] is not None):
        raise ValueError("A1 metadata does not describe the approved unpinned matrix")
    cases = rb.build_experiments(EXPERIMENTS, p_opt=1, threads_list=WORKERS)
    expected = {(c.exp_id, c.variant, str(metadata["n_large"] if c.exp_id in ("E03", "E04") else c.n),
                 str(c.threads)): c for c in cases}
    groups = defaultdict(dict)
    for row in raw:
        case_key = key(row)
        run_idx = int(row["run_idx"])
        if (case_key not in expected or run_idx not in range(8) or run_idx in groups[case_key]
                or row["is_warmup"] != str(int(run_idx == 0))):
            raise ValueError(f"Unexpected or duplicate A1 run: {case_key}, run_idx={run_idx}")
        # E03/E04 N comes from the actual A1 run, including the permitted 50M fallback.
        case = expected[case_key]
        validate_run(row, case, metadata)
        groups[case_key][run_idx] = row
    if expected.keys() != groups.keys() or any(set(group) != set(range(8)) for group in groups.values()):
        raise ValueError("Incomplete A1 matrix or missing warmup/measurement")
    measured = [group[i] for group in groups.values() for i in range(1, 8)]
    if (quality["configurations"] != Counter(k[0] for k in groups)
            or quality["warmups"] != len(groups) or quality["measured"] != len(measured)
            or quality["official_attempts"]["OK"] != len(raw)
            or quality["max_rel_error"] != max(float(r["rel_error"]) for r in measured)):
        raise ValueError("A1 quality.json differs from raw CSV")

    rows = rb.build_a1_summary(measured)
    by_key = {key(row): row for row in rows}
    for row in rows:
        exp, variant, n, p = key(row)
        group = groups[key(row)]
        trials = [group[i] for i in range(1, 8)]
        for phase in PHASES:
            values = [float(r[f"t_{phase}_ms"]) for r in trials if r[f"t_{phase}_ms"]]
            stats = timing_stats(values) if values else dict.fromkeys(STATS, "")
            row.update({f"t_{phase}_{stat}_ms": value for stat, value in stats.items()})
        baseline_exp = "E03" if exp == "E04" else exp
        baseline = by_key[(baseline_exp, "seq", n, "1")]
        speedup = float(baseline["t_compute_median_ms"]) / row["t_compute_median_ms"]
        row.update(reps=trials[0]["reps"], baseline_exp_id=baseline_exp, speedup_vs_seq_median=speedup,
                   efficiency_vs_seq_median=speedup / int(p), efficiency_pct=100 * (speedup / int(p)),
                   max_rel_error=max(float(r["rel_error"]) for r in trials),
                   false_sharing_over_padded="")
        if exp == "E04" and variant == "omp_padded":
            other = by_key[(exp, "omp_false_sharing", n, p)]
            row["false_sharing_over_padded"] = float(other["t_compute_median_ms"]) / row["t_compute_median_ms"]
    return sorted(rows, key=lambda r: (r["exp_id"], VARIANTS.index(r["variant"]), int(r["threads"])))


def check_reference(rows, reference):
    expected = {key(r): r for r in rows}
    supplied = {key(r): r for r in reference}
    required = {*rb.A1_SUMMARY_COLUMNS, "baseline_exp_id", "efficiency_pct", "max_rel_error",
                "t_init_median_ms", "t_total_median_ms", "t_comm_median_ms", "false_sharing_over_padded"}
    if len(supplied) != len(reference) or supplied.keys() != expected.keys():
        raise ValueError("A1 summary CSV has duplicate, missing or unexpected configurations")
    for case, row in supplied.items():
        if not required.issubset(row):
            raise ValueError("A1 summary CSV lacks official columns")
        for field, actual in row.items():
            value = expected[case][field]
            if actual != str(value) and (actual == "" or value == "" or not (
                field not in (*IDENTITY, "machine_id", "schedule", "status", "baseline_exp_id")
                and math.isclose(float(actual), float(value), rel_tol=1e-12, abs_tol=1e-12)
            )):
                raise ValueError(f"A1 summary CSV differs from raw: {case} {field}")


def read_metadata(source):
    (path,) = (source / "raw").glob("machine_*.json")
    return json.loads(path.read_text(encoding="utf-8")), json.loads(
        (source / "quality.json").read_text(encoding="utf-8")
    )


def fastest(rows):
    return [
        min((r for r in rows if r["exp_id"] == exp and r["variant"] == variant),
            key=lambda r: (r["t_compute_median_ms"], int(r["threads"])))
        for exp in SWEEP for variant in VARIANTS[:-1]
    ]


def pairs(rows, experiments, left, right, fields):
    by_key = {(r["exp_id"], r["variant"], int(r["threads"])): r for r in rows}
    output = []
    for exp in experiments:
        for p in WORKERS:
            a = by_key[exp, left, p]
            b = by_key[exp, right, p]
            output.append({
                "exp_id": exp, "n": a["n"], "threads": p,
                **{f"{prefix}_{f}": row[f] for prefix, row in ((left, a), (right, b)) for f in fields},
                "ratio": a["t_compute_median_ms"] / b["t_compute_median_ms"],
            })
    return output
