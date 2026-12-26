"""Validate an extended A1 run and regenerate its CSVs, LaTeX tables and figures."""

import argparse
import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import plot_results as plots
import run_benchmarks as bench
import summarize_a1 as a1
from run_a1_mpi_extended import ATTEMPTS, RUNS, SIZES, VARIANTS, WARMUPS, WORKERS, matrix


COMPUTE = "t_compute_median_ms"
TOTAL = "t_total_median_ms"
COMM = "t_comm_median_ms"
STYLES = {
    "omp_reduction": ("#257de0", "o", "OpenMP Reduction"),
    "mpi": ("#ec4647", "s", "MPI"),
}


def summarize(source):
    quality = json.loads((source / "quality.json").read_text(encoding="utf-8"))
    meta = json.loads((source / "machine.json").read_text(encoding="utf-8"))
    plan = json.loads((source / "matrix.json").read_text(encoding="utf-8"))
    raw = plots.load_rows(source / "raw.csv")
    cases = {(c.n, c.variant, c.threads): c for c in matrix()}
    if quality["status"] != "OK" or (quality["configurations_completed"], quality["warmups"],
            quality["measured"]) != (len(cases), len(cases) * WARMUPS, len(cases) * RUNS):
        raise ValueError("The run did not complete the official matrix")
    if len(plan) != len(cases):
        raise ValueError("Invalid matrix.json length")
    for item, case in zip(plan, cases.values()):
        if item["case"] != asdict(case) or (item["warmup"], item["runs"]) != (WARMUPS, RUNS):
            raise ValueError("matrix.json differs from the expected configuration")
    groups = defaultdict(dict)
    for row in raw:
        key = (int(row["n"]), row["variant"], int(row["threads"]))
        index = int(row["run_idx"])
        if (key not in cases or index not in range(ATTEMPTS) or index in groups[key]
                or row["exp_id"] != "E17" or row["is_warmup"] != str(int(index < WARMUPS))
                or row["verification_status"] != "PASS"):
            raise ValueError(f"Unexpected or duplicate run {key}, index={index}")
        a1.validate_run(row, cases[key], meta)
        if float(row["ref_value"]) != quality["references"][str(key[0])]:
            raise ValueError(f"Inconsistent input reference for {key}")
        wall = float(row["wall_seconds"])
        if not math.isfinite(wall) or wall <= 0:
            raise ValueError(f"Invalid subprocess duration for {key}")
        groups[key][index] = row
    if (set(groups) != set(cases) or any(set(g) != set(range(ATTEMPTS)) for g in groups.values())
            or quality["max_rel_error"] != max(float(r["rel_error"]) for r in raw)):
        raise ValueError("Raw CSV disagrees with the expected runs or quality.json")

    summary = {}
    for key, case in cases.items():
        n, variant, p = key
        trials = [groups[key][i] for i in range(WARMUPS, ATTEMPTS)]
        row = dict(n=n, variant=variant, p=p, reps=case.reps, runs=RUNS, status="OK")
        for field in ("t_init_ms", "t_compute_ms", "t_total_ms", "t_comm_ms",
                      "peak_rss_bytes", "wall_seconds"):
            name, unit = field.rsplit("_", 1)
            values = [float(r[field]) for r in trials if r[field] != ""]
            stats = a1.timing_stats(values) if values else dict.fromkeys(a1.STATS, "")
            row.update({f"{name}_{stat}_{unit}": value for stat, value in stats.items()})
        row["max_rel_error"] = max(float(r["rel_error"]) for r in trials)
        summary[key] = row

    for (n, variant, p), row in summary.items():
        seq = summary[n, "seq", 1]
        self_1 = summary[n, variant, 1]
        s_seq = seq[COMPUTE] / row[COMPUTE]
        s_self = self_1[COMPUTE] / row[COMPUTE]
        row.update(s_seq=s_seq, s_self=s_self, e_self=s_self / p, e_seq=s_seq / p,
                   s_total=seq[TOTAL] / row[TOTAL],
                   communication_ratio=row[COMM] / row[COMPUTE] if variant == "mpi" else "")
    return summary


def save_csv(path, rows):
    bench.write_csv_rows(path, list(rows[0]), rows)


def comparisons(summary):
    pairs = []
    for n in SIZES:
        for p in WORKERS:
            omp, mpi = (summary[n, v, p] for v in VARIANTS[1:])
            fields = (COMPUTE, "t_compute_q1_ms", "t_compute_q3_ms", TOTAL, "s_seq", "s_total")
            pairs.append(dict(n=n, p=p, **{f"{r['variant']}_{f}": r[f]
                         for r in (omp, mpi) for f in fields}, mpi_t_comm_median_ms=mpi[COMM],
                         mpi_communication_ratio=mpi["communication_ratio"],
                         ratio=omp[COMPUTE] / mpi[COMPUTE], total_ratio=omp[TOTAL] / mpi[TOTAL]))
    return pairs


def fastest(summary):
    output = []
    for n in SIZES:
        for variant in VARIANTS:
            group = [r for r in summary.values() if (r["n"], r["variant"]) == (n, variant)]
            for metric in (COMPUTE, TOTAL):
                best = min(group, key=lambda r: (r[metric], r["p"]))
                output.append({"criterion": metric, **best})
    return output


def save_figures(summary, out):
    plt = plots.plt
    out.mkdir(exist_ok=True)
    for metric, name, title, ylabel in (
        (COMPUTE, "01_compute", "Thời gian tính toán của OpenMP Reduction và MPI", "Thời gian (ms)"),
        ("s_seq", "02_speedup", "Hệ số tăng tốc của OpenMP Reduction và MPI", "Tăng tốc so với tuần tự (×)"),
        (COMM, "03_mpi_reduce", "Thời gian trong MPI_Reduce trên tiến trình gốc", "Thời gian (ms)"),
    ):
        reduce = metric == COMM
        variants = ("mpi",) if reduce else VARIANTS[1:]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained", facecolor="white")
        fig.suptitle(title)
        for ax, n in zip(axes, SIZES):
            ax.set_title(f"N = {n:,}".replace(",", " "))
            for variant in variants:
                rows = [summary[n, variant, p] for p in WORKERS]
                y = [r[metric] for r in rows]
                color, marker, label = STYLES[variant]
                style = dict(color=color, marker=marker, label=label, linewidth=1.8, markersize=5)
                if metric in (COMPUTE, COMM):
                    prefix = metric.removesuffix("_median_ms")
                    ax.errorbar(WORKERS, y, yerr=[
                        [r[metric] - r[f"{prefix}_q1_ms"] for r in rows],
                        [r[f"{prefix}_q3_ms"] - r[metric] for r in rows]], capsize=3, **style)
                else:
                    ax.plot(WORKERS, y, **style)
            if metric == "s_seq":
                ax.axhline(1, color=plots.REFERENCE_COLOR, linestyle="--", label="Mốc tuần tự")
            ax.set(xticks=WORKERS, ylim=(0, None), ylabel=ylabel,
                   xlabel="Số tiến trình" if reduce else "Số luồng hoặc tiến trình")
        note = {
            COMPUTE: "Trung vị và khoảng Q1–Q3 từ 7 lượt đo mỗi cấu hình",
            "s_seq": "Cùng mốc tuần tự của đợt đo cho mỗi kích thước",
            COMM: "Trung vị và khoảng Q1–Q3, gồm thời gian chờ trong MPI_Reduce tại rank 0",
        }[metric]
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, title=note, loc="outside lower center",
                   ncols=len(handles), frameon=False)
        with plt.rc_context({"pdf.fonttype": 42, "savefig.facecolor": "white"}):
            for suffix in ("pdf", "png"):
                fig.savefig(out / f"{name}.{suffix}", dpi=300)
        plt.close(fig)


def save_tables(summary, best, path):
    sections = []
    for n in SIZES:
        seq_seconds = summary[n, "seq", 1][COMPUTE] / 1000
        caption = f"MPI với N = {n}, thời gian tính toán tuần tự {seq_seconds:.8g} s"
        rows = [dict(p=p, seconds=f"{summary[n, 'mpi', p][COMPUTE] / 1000:.8g}",
                     speedup=f"{summary[n, 'mpi', p]['s_seq']:.4f}",
                     efficiency=f"{100 * summary[n, 'mpi', p]['e_seq']:.2f}%") for p in WORKERS]
        sections.append(plots._longtable(caption, rows, [
            ("Số tiến trình", "p"), ("Thời gian (s)", "seconds"), ("Tăng tốc", "speedup"),
            ("Hiệu suất", "efficiency")]))
    rows = []
    for row in best:
        variant = row["variant"]
        if variant in STYLES and row["criterion"] == COMPUTE:
            rows.append(dict(n=row["n"], variant=STYLES[variant][2], p=row["p"],
                             seconds=f"{row[COMPUTE]/1000:.8g}", speedup=f"{row['s_seq']:.4f}",
                             efficiency=f"{100 * row['e_seq']:.2f}%"))
    sections.append(plots._longtable("Cấu hình có thời gian tính toán thấp nhất theo kích thước",
                    rows, [("N", "n"), ("Biến thể", "variant"), ("Luồng hoặc tiến trình", "p"),
                           ("Thời gian (s)", "seconds"), ("Tăng tốc", "speedup"),
                           ("Hiệu suất", "efficiency")]))
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    source = parser.parse_args().source
    summary = summarize(source)
    best = fastest(summary)
    save_csv(source / "summary.csv", list(summary.values()))
    save_csv(source / "comparison.csv", comparisons(summary))
    save_csv(source / "fastest.csv", best)
    save_tables(summary, best, source / "tables.tex")
    save_figures(summary, source / "figures")


if __name__ == "__main__":
    main()
