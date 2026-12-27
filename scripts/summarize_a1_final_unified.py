"""Audit a unified A1 measurement and regenerate report tables and figures."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import run_a1_final_unified as run
import run_a1_mpi_extended as extended
import run_a1_official as official
import summarize_a1 as a1
from summarize_a1_mpi_extended import COMM, COMPUTE, TOTAL, comparisons, save_csv


WALL = "wall_median_seconds"
OMP = ("omp_false_sharing", "omp_padded", "omp_reduction")
PARALLEL = ("omp_reduction", "mpi")
SCOPES = {COMPUTE: "Tính toán", TOTAL: "Khởi tạo và tính toán", WALL: "Toàn bộ chương trình"}
STYLES = {
    "seq": ("#333333", "o", "Tuần tự"),
    "seq_simd": ("#666666", "o", "Tuần tự + SIMD"),
    "omp_false_sharing": ("#8e4f99", "^", "False Sharing"),
    "omp_padded": ("#167d67", "D", "Padding"),
    "omp_reduction": ("#2166ac", "o", "OpenMP Reduction"),
    "mpi": ("#bd4726", "s", "MPI"),
}
METRICS = {
    "t_init_ms": ("t_init", "ms"),
    "t_compute_ms": ("t_compute", "ms"),
    "t_total_ms": ("t_total", "ms"),
    "t_comm_ms": ("t_comm", "ms"),
    "wall_seconds": ("wall", "seconds"),
    "bandwidth_gbps": ("bandwidth", "gbps"),
    "peak_rss_bytes": ("peak_rss", "bytes"),
    "rel_error": ("rel_error", ""),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact_references():
    # The generator repeats every 1024 global indices. Multiply the actual
    # binary64 inputs as rational numbers for an independent reference.
    terms = [Fraction(1.0 + (i % 1024) * 1e-3) * Fraction(0.5 + ((7*i + 3) % 512) * 1e-3)
             for i in range(1024)]
    period = sum(terms)
    return {str(n): float((n // 1024) * period + sum(terms[:n % 1024])) for n in run.SIZES}


def audit(source, quality, runs):
    cases = run.matrix(runs)
    rounds = run.schedule(cases, runs)
    count = len(cases)
    require(quality["status"] in ("MEASURED", "OK"), "Official measurements are incomplete")
    require((quality["pilot"], quality["configurations"], quality["warmups"], quality["measured"])
            == (count, count, count, count * runs), "Unexpected quality counts")
    expected_refs = exact_references()
    require(quality["references"] == expected_refs, "Kahan reference differs from exact binary64 inputs")
    plan = read_json(source / "matrix.json")
    meta = read_json(source / "metadata.json")
    require(len(plan) == len(rounds), "Unexpected number of rounds in the plan")
    require(all(len(block) == count for block in plan), "Unexpected configuration count in plan")
    groups = defaultdict(list)

    def check_attempt(case, record, index):
        require(record["case"] == asdict(case) and record["run_idx"] == index
                and record["status"] == "OK" and record["returncode"] == 0
                and not record["stderr"].strip(), f"Invalid invocation at round {index}: {case}")
        payload = extended.VALIDATE(case, record["stdout"])
        require(payload == record["payload"] and payload["ref_value"] == expected_refs[str(case.n)],
                f"Unexpected CLI result at round {index}: {case}")
        require(math.isfinite(record["wall_seconds"]) and
                record["wall_seconds"] * 1000 >= payload["t_init_ms"] + case.reps * payload["t_compute_ms"],
                f"Inconsistent wall time at round {index}: {case}")

    with (source / "pilot.jsonl").open(encoding="utf-8") as logs:
        pilot_cases = {(case.n, case.variant, case.threads): case for case in cases}
        for line in logs:
            record = json.loads(line)
            c = record["case"]
            case = pilot_cases.pop((c["n"], c["variant"], c["threads"]))
            check_attempt(case, record, -1)
        require(not pilot_cases, "Missing pilot logs")

    max_error = 0
    with (source / "raw.csv").open(encoding="utf-8", newline="") as raw, \
            (source / "attempts.jsonl").open(encoding="utf-8") as logs:
        reader = csv.DictReader(raw)
        require(reader.fieldnames == run.COLUMNS, "Unexpected raw.csv header")
        for index, (block, items) in enumerate(zip(rounds, plan, strict=True)):
            for position, (case, planned) in enumerate(zip(block, items, strict=True), start=1):
                row, record = next(reader), json.loads(next(logs))
                check_attempt(case, record, index)
                require(planned == {"case": asdict(case), "command": record["command"]},
                        f"Invocation differs from fixed schedule at round {index}, position {position}")
                expected = run.make_row(case, index, position, record, meta)
                require(row == {key: str(value) for key, value in expected.items()},
                        f"Raw CSV differs from invocation at round {index}, position {position}")
                a1.validate_run(row, case, meta)
                max_error = max(max_error, float(row["rel_error"]))
                if index:
                    groups[case.n, case.variant, case.threads].append(row)
        require(next(reader, None) is None and next(logs, None) is None, "Unexpected trailing runs")
    require(max_error == quality["max_rel_error"], "Error maximum disagrees with quality.json")
    return groups


def summarize(groups, runs):
    output = {}
    for case in run.matrix(runs):
        key = case.n, case.variant, case.threads
        trials = groups[key]
        require(len(trials) == runs, f"Unexpected sample count for {key}")
        row = dict(n=case.n, variant=case.variant, p=case.threads, reps=case.reps, runs=len(trials))
        for field, (name, unit) in METRICS.items():
            values = [float(r[field]) for r in trials if r[field] != ""]
            stats = a1.timing_stats(values) if values else dict.fromkeys(a1.STATS, "")
            row.update({stat_key(name, stat, unit): value for stat, value in stats.items()})
        row["max_rel_error"] = row["rel_error_max"]
        output[key] = row
    for (n, variant, p), row in output.items():
        seq, self_1 = output[n, "seq", 1], output[n, variant, 1]
        speed, speed_self = seq[COMPUTE] / row[COMPUTE], self_1[COMPUTE] / row[COMPUTE]
        row.update(s_seq=speed, e_seq=speed/p, s_self=speed_self, e_self=speed_self/p,
                   s_total=seq[TOTAL] / row[TOTAL],
                   communication_ratio=row[COMM] / row[COMPUTE] if variant == "mpi" else "")
    return output


def stat_key(name, stat, unit):
    return f"{name}_{stat}_{unit}" if unit else f"{name}_{stat}"


def audit_statistics(source, groups):
    with (source / "summary.csv").open(encoding="utf-8", newline="") as stream:
        aggregate = {(int(r["n"]), r["variant"], int(r["p"])): r for r in csv.DictReader(stream)}
    require(set(aggregate) == set(groups), "Summary matrix mismatch")
    for key, trials in groups.items():
        row = aggregate[key]
        for field, (name, unit) in METRICS.items():
            if field == "t_comm_ms" and key[1] != "mpi":
                require(all(row[stat_key(name, stat, unit)] == "" for stat in a1.STATS),
                        f"Unexpected communication stats for {key}")
                continue
            v = sorted(float(trial[field]) for trial in trials)
            q1, median, q3 = statistics.quantiles(v, method="inclusive")
            shifted = [x - median for x in v]
            avg = math.fsum(shifted) / len(v)
            expected = dict(min=v[0], q1=q1, median=median, q3=q3, max=v[-1], iqr=q3 - q1,
                            std=math.sqrt(math.fsum((x - avg)**2 for x in shifted) / (len(v) - 1)))
            for stat, value in expected.items():
                require(math.isclose(float(row[stat_key(name, stat, unit)]), value, rel_tol=1e-12),
                        f"Independent {stat} check failed for {key} / {field}")
        n, variant, p = key
        for speed, efficiency, baseline in (
            ("s_seq", "e_seq", (n, "seq", 1)), ("s_self", "e_self", (n, variant, 1))
        ):
            base = statistics.median(float(v["t_compute_ms"]) for v in groups[baseline])
            expected = base / statistics.median(float(v["t_compute_ms"]) for v in trials)
            require(float(row[speed]) == expected and float(row[efficiency]) == expected / p,
                    f"Independent speedup check failed for {key}")


def winners(summary):
    result = []
    for n in run.SIZES:
        for variant in run.VARIANTS:
            group = [r for r in summary.values() if (r["n"], r["variant"]) == (n, variant)]
            for metric in SCOPES:
                result.append({"criterion": metric, **min(group, key=lambda r: (r[metric], r["p"]))})
    return result


def seconds(ms):
    return f"{ms/1000:.8f}"


def size_label(n):
    return f"$N = 10^{{{len(str(n))-1}}}$"


def tables(summary, best, source):
    sections = []
    export = source / "tables"
    export.mkdir(exist_ok=True)

    def add(name, caption, headings, rows, bold=()):
        with (export / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([h.replace(r"\%", "%") for h in headings])
            writer.writerows(rows)
        lines = [r"\begin{table}[H]", r"\centering",
                 r"\begin{tabular}{l" + "r" * (len(headings)-1) + "}", r"\toprule",
                 " & ".join(headings) + r" \\", r"\midrule"]
        for i, row in enumerate(rows):
            cells = [rf"\textbf{{{cell}}}" for cell in row] if i in bold else row
            lines.append(" & ".join(cells) + r" \\")
        sections.append("\n".join([*lines, r"\bottomrule", r"\end{tabular}",
                                    rf"\caption{{{caption}}}", r"\end{table}"]))

    for n in run.SIZES:
        seq, simd = (seconds(summary[n, v, 1][COMPUTE]) for v in ("seq", "seq_simd"))
        for v, unit in (("omp_reduction", "Số luồng"), ("mpi", "Số tiến trình")):
            group = [summary[n, v, p] for p in run.WORKERS]
            rows = [["Tuần tự", "1", seq, "1.000000", "1.000000"]]
            candidates = [summary[n, "seq", 1]]
            if v == "omp_reduction":
                r = summary[n, "seq_simd", 1]
                rows.append(["Tuần tự + SIMD", "1", simd, f"{r['s_seq']:.6f}", f"{r['e_seq']:.6f}"])
                candidates.append(r)
            candidates.extend(group)
            rows.extend([STYLES[v][2], str(r["p"]), seconds(r[COMPUTE]),
                         f"{r['s_seq']:.6f}", f"{r['e_seq']:.6f}"] for r in group)
            add(f"{v}_{n}", f"Thời gian tính toán của {STYLES[v][2]} với {size_label(n)}",
                ["Phiên bản", unit, "Thời gian (s)", "Tăng tốc", "Hiệu suất"], rows,
                [min(range(len(rows)), key=lambda i: candidates[i][COMPUTE])])
        accum = [[summary[n, v, p][COMPUTE] for v in OMP] for p in run.WORKERS]
        add(f"cong_don_{n}", f"Thời gian tính toán của ba phương án cộng dồn với {size_label(n)}",
            ["Số luồng", "False Sharing (s)", "Padding (s)", "Reduction (s)"],
            [[str(p), *map(seconds, values)] for p, values in zip(run.WORKERS, accum)],
            [min(range(len(accum)), key=lambda i: min(accum[i]))])
        mpi = [summary[n, "mpi", p] for p in run.WORKERS]
        add(f"mpi_reduce_{n}", rf"Thời gian trong MPI\_Reduce tại tiến trình gốc với {size_label(n)}",
            ["Số tiến trình", "Tính toán (s)", "Trung vị Reduce (s)", "Q1 (s)", "Q3 (s)", "Tỷ lệ"],
            [[str(r["p"]), seconds(r[COMPUTE]), seconds(r[COMM]), seconds(r["t_comm_q1_ms"]),
              seconds(r["t_comm_q3_ms"]), f"{r['communication_ratio']:.6f}"] for r in mpi],
            [mpi.index(min(mpi, key=lambda r: r[COMPUTE]))])

    rows, bold = [], []
    for n in run.SIZES:
        pair = [r for r in best if r["n"] == n and r["variant"] in PARALLEL and r["criterion"] == COMPUTE]
        bold.append(len(rows) + pair.index(min(pair, key=lambda r: r[COMPUTE])))
        rows.extend([str(n), STYLES[r["variant"]][2], str(r["p"]), seconds(r[COMPUTE]),
                     f"{r['s_seq']:.6f}", f"{r['e_seq']:.6f}"] for r in pair)
    add("tot_nhat", "Cấu hình có thời gian tính toán thấp nhất của OpenMP Reduction và MPI",
        ["N", "Phiên bản", "Số luồng/tiến trình", "Thời gian (s)", "Tăng tốc", "Hiệu suất"], rows, bold)

    for n in run.SIZES:
        by_scope = {(r["variant"], r["criterion"]): r for r in best if r["n"] == n}
        rows = []
        for variant in run.VARIANTS:
            compute, total, wall = [by_scope[variant, metric] for metric in SCOPES]
            rows.append([STYLES[variant][2], f"{seconds(compute[COMPUTE])} ({compute['p']})",
                         f"{seconds(total[TOTAL])} ({total['p']})", f"{wall[WALL]:.8f} ({wall['p']})"])
        add(f"pham_vi_{n}", f"Trung vị thấp nhất theo từng phạm vi với {size_label(n)}. "
            "Số trong ngoặc là số luồng hoặc tiến trình tối ưu của cột tương ứng.",
            ["Phiên bản", "Tính toán (s)", "Khởi tạo + tính toán (s)", "Toàn chương trình (s)"],
            rows, [min(range(len(rows)), key=lambda i: by_scope[run.VARIANTS[i], COMPUTE][COMPUTE])])
    (source / "tables.tex").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def audit_tables(source):
    tex = (source / "tables.tex").read_text(encoding="utf-8")
    sections = re.findall(r"\\midrule\n(.*?)\\bottomrule", tex, flags=re.S)
    names = [f"{tag}_{n}" for n in run.SIZES
             for tag in ("omp_reduction", "mpi", "cong_don", "mpi_reduce")]
    names += ["tot_nhat", *(f"pham_vi_{n}" for n in run.SIZES)]
    for name, section in zip(names, sections, strict=True):
        values = [re.sub(r"\\textbf\{([^{}]*)\}", r"\1", line[:-3]).split(" & ")
                  for line in section.splitlines()]
        with (source / "tables" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream)
            next(rows)
            require(list(rows) == values, f"CSV/LaTeX mismatch for {name}")


def superlinear(summary, groups):
    rows = []
    for key, row in summary.items():
        n, variant, p = key
        for metric, baseline in (("e_seq", (n, "seq", 1)), ("e_self", (n, variant, 1))):
            if row[metric] <= 1:
                continue
            same_round = [float(a["t_compute_ms"]) / (p * float(b["t_compute_ms"]))
                          for a, b in zip(groups[baseline], groups[key], strict=True)]
            q1, median, q3 = statistics.quantiles(same_round, method="inclusive")
            midpoint = len(same_round) // 2
            rows.append(dict(n=n, variant=variant, p=p, baseline=baseline[1], kind=metric,
                             efficiency=row[metric], round_median=median, round_q1=q1,
                             round_q3=q3, rounds_above_one=sum(x > 1 for x in same_round),
                             first_half_median=statistics.median(same_round[:midpoint]),
                             final_half_median=statistics.median(same_round[midpoint:])))
    return rows


def readme(source, quality, summary, best, over_one, runs):
    lookup = {(r["n"], r["variant"], r["criterion"]): r for r in best}
    meta = read_json(source / "metadata.json")
    power_plan = meta["power_scheme"].rsplit("(", 1)[-1].rstrip(")")
    lines = [
        "# Thực nghiệm A1 — Tích vô hướng của hai vectơ", "",
        f"Đã chạy {quality['configurations']} cấu hình, {quality['pilot']} lượt pilot, "
        f"{quality['warmups']} lượt warmup và {quality['measured']} lượt đo hợp lệ. "
        f"Sai số tương đối lớn nhất trong warmup và đo chính thức là {quality['max_rel_error']:.3e}. "
        "Tham chiếu long double kết hợp Kahan khớp giá trị tính độc lập bằng số hữu tỷ "
        "trên các đầu vào binary64, sau khi làm tròn về double.", "",
        f"Máy {meta['cpu_model'].strip()}, {meta['physical_cores']} lõi vật lý, "
        f"{meta['logical_threads']} luồng logic, {meta['memory_before']['total'] / 2**30:.2f} GiB RAM, "
        f"{meta['os']}. Máy cắm AC và dùng chế độ {power_plan} khi đo. "
        f"Trình biên dịch {meta['compiler']}. Phiên bản MS-MPI {meta['mpi_runtime_version']}.", "",
        "## Trung vị thời gian tính toán thấp nhất", "",
        "| N | Tuần tự (s) | Tuần tự + SIMD (s) | Tăng tốc SIMD | Reduction (p, s) | MPI (p, s) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for n in run.SIZES:
        seq, simd = (summary[n, v, 1] for v in ("seq", "seq_simd"))
        omp, mpi = (lookup[n, v, COMPUTE] for v in PARALLEL)
        lines.append(f"| {n:,} | {seconds(seq[COMPUTE])} | {seconds(simd[COMPUTE])} | "
                     f"{simd['s_seq']:.6f} | {omp['p']}, {seconds(omp[COMPUTE])} | "
                     f"{mpi['p']}, {seconds(mpi[COMPUTE])} |")

    lines.extend(["", "## Ảnh hưởng của kích thước và cách cộng dồn", "",
                  "Mỗi thời gian bên dưới là trung vị của cấu hình nhanh nhất trong nhóm tương ứng."])
    for n in run.SIZES:
        fs, pad, omp, mpi = (lookup[n, v, COMPUTE] for v in (*OMP, "mpi"))
        a, b = sorted([omp, mpi], key=lambda r: r[COMPUTE])
        pad_ratio = fs[COMPUTE] / pad[COMPUTE]
        pair_ratio = b[COMPUTE] / a[COMPUTE]
        omp_q1, omp_q3 = (omp[f"t_compute_{q}_ms"] for q in ("q1", "q3"))
        mpi_q1, mpi_q3 = (mpi[f"t_compute_{q}_ms"] for q in ("q1", "q3"))
        overlap = "giao nhau" if max(omp_q1, mpi_q1) <= min(omp_q3, mpi_q3) else "tách nhau"
        lines.extend(["", f"- N = {n:,}. False Sharing đạt {seconds(fs[COMPUTE])} s tại p = {fs['p']}, "
                      f"Padding đạt {seconds(pad[COMPUTE])} s tại p = {pad['p']} và Reduction "
                      f"đạt {seconds(omp[COMPUTE])} s tại p = {omp['p']}. Tỷ số thời gian False Sharing/Padding "
                      f"là {pad_ratio:.3f}. {STYLES[a['variant']][2]} có trung vị tính toán thấp hơn trong cặp "
                      f"Reduction và MPI, với tỷ số thời gian {pair_ratio:.3f}. "
                      f"Hai khoảng Q1–Q3 của hai cấu hình tốt nhất {overlap}."])
    smallest, largest = run.SIZES[0], run.SIZES[-1]
    growth = []
    for variant in ("seq", "seq_simd", *PARALLEL):
        ratio = lookup[largest, variant, COMPUTE][COMPUTE] / lookup[smallest, variant, COMPUTE][COMPUTE]
        growth.append(f"{STYLES[variant][2]} {ratio:.2f} lần")
    lines.extend(["", f"Khi N tăng 100 lần, thời gian tính toán tốt nhất tăng {', '.join(growth)}. "
                  "Với N nhỏ nhất, thời gian mỗi lượt tính toán là trung bình của 10 lần lặp trên cùng cặp "
                  "vectơ. Với hai N còn lại, mỗi lượt tính toán chạy một lần. Số lần lặp và khả năng "
                  "tái sử dụng cache cần được tính đến khi so sánh theo N.", "",
                  "## Chi phí MPI_Reduce và phạm vi đo", ""])
    for n in run.SIZES:
        mpi = lookup[n, "mpi", COMPUTE]
        costliest = max((summary[n, "mpi", p] for p in run.WORKERS),
                        key=lambda r: r["communication_ratio"])
        lines.append(f"- N = {n:,}. Ở p = {mpi['p']} tối ưu theo tính toán, trung vị MPI_Reduce "
                     f"là {seconds(mpi[COMM])} s ({mpi['communication_ratio']:.2%} của trung vị tính toán). "
                     f"Tỷ lệ lớn nhất theo p quan sát được là {costliest['communication_ratio']:.2%} "
                     f"tại p = {costliest['p']}.")
        for scope in (TOTAL, WALL):
            a, b = (lookup[n, v, scope] for v in PARALLEL)
            scale = 1 if scope == WALL else 1000
            lines.append(f"  - {SCOPES[scope]}. Reduction p = {a['p']}, {a[scope]/scale:.8f} s. "
                         f"MPI p = {b['p']}, {b[scope]/scale:.8f} s.")
    mpi_scope = ("Timer tính toán MPI lấy thời gian dài nhất trong các rank, chia cho reps, "
                 "và bao gồm MPI_Reduce cộng kết quả. Timer khởi tạo lấy thời gian cấp phát và điền dữ liệu "
                 "dài nhất trong các rank. MPI_MAX tổng hợp số đo sau khi cả hai timer đã dừng. "
                 if "runs_per_configuration" in meta else
                 "Timer tính toán MPI chạy trên rank 0 và bao gồm tập hợp MPI_Reduce. ")
    lines.extend(["", mpi_scope +
                  "Timer Reduce gồm cả thời gian rank 0 chờ các tiến trình khác. Tỷ lệ trong bảng "
                  "là tỷ số của hai trung vị. Tổng khởi tạo và tính toán bằng một lần khởi tạo cộng "
                  "thời gian tính toán trung bình trên mỗi lần lặp. Thời gian toàn chương trình bao gồm "
                  "khởi động tiến trình, tất cả lần lặp, kiểm chứng và kết thúc. MPI kiểm chứng bằng "
                  "cách sinh lại dữ liệu trên rank 0, còn các bản kia đọc hai vectơ đã cấp phát. "
                  "So sánh toàn chương trình vì thế phản ánh cả hai cách kiểm chứng.", "",
                  "## Hiệu suất vượt 1 và giới hạn diễn giải", ""])
    if over_one:
        lines.append("Mỗi dòng xét một mốc mà hiệu suất từ trung vị vượt 1. "
                     "Số lượt vượt 1, khoảng Q1–Q3 và hai nửa đợt lấy từ tỷ lệ ghép theo vòng.")
        for row in over_one:
            baseline = "tuần tự" if row["kind"] == "e_seq" else "cùng phiên bản tại p = 1"
            lines.append(f"- {STYLES[row['variant']][2]}, N = {row['n']:,}, p = {row['p']}, "
                         f"mốc {baseline}. Hiệu suất {row['efficiency']:.6f}, "
                         f"vượt 1 trong {row['rounds_above_one']}/{runs} vòng, "
                         f"Q1–Q3 [{row['round_q1']:.6f}, {row['round_q3']:.6f}], "
                         f"hai nửa đợt {row['first_half_median']:.6f} và {row['final_half_median']:.6f}.")
    else:
        lines.append("Hiệu suất từ trung vị không vượt 1 với cả hai mốc.")
    if not any(row["p"] > 1 for row in over_one):
        lines.append("Mọi cấu hình p > 1 có hiệu suất từ trung vị không vượt 1 với cả hai mốc.")
    spread = max(summary.values(), key=lambda r: r["t_compute_iqr_ms"] / r[COMPUTE])
    tail = max(summary.values(), key=lambda r: r["t_compute_max_ms"] / r[COMPUTE])
    lines.extend(["", "Ở p = 1, tỷ lệ so với tuần tự phản ánh khác biệt giữa các phiên bản.",
                  f"Tỷ số IQR/trung vị tính toán lớn nhất là {spread['t_compute_iqr_ms']/spread[COMPUTE]:.2%} "
                  f"ở {STYLES[spread['variant']][2]}, N = {spread['n']:,}, p = {spread['p']}. "
                  f"Tỷ số cực đại/trung vị lớn nhất là {tail['t_compute_max_ms']/tail[COMPUTE]:.3f} "
                  f"ở {STYLES[tail['variant']][2]}, N = {tail['n']:,}, p = {tail['p']}."])
    lines.extend(["", "Bộ số liệu mô tả một đợt đo trên một máy. Các khoảng Q1–Q3 mô tả "
                  "độ phân tán trong đợt. Việc chọn p có trung vị nhỏ nhất dùng chính mẫu đo, "
                  "nên các cấu hình có kết quả gần nhau có thể đổi thứ hạng ở đợt độc lập. "
                  "Mốc tuần tự dùng cờ biên dịch khác với các bản song song, nên tăng tốc theo mốc "
                  "tuần tự kết hợp hiệu ứng số worker và hiệu ứng phiên bản. Cache, bộ lập lịch và "
                  "các lõi P/E có thể ảnh hưởng kết quả. Băng thông hiệu dụng dùng 16N byte chia cho "
                  "thời gian tính toán. Peak RSS MPI là tổng đỉnh riêng từng rank, có thể đạt ở các thời điểm khác nhau.",
                  "", "## Tệp và lệnh tái lập", "",
                  "- `raw.csv` chứa cả warmup và lượt đo. `pilot.jsonl` lưu pilot riêng. "
                  "`attempts.jsonl` lưu lệnh, thứ tự thực tế, stdout, stderr và thời gian wall.",
                  "- `matrix.json` lưu lịch seed cố định. `metadata.json` lưu môi trường, cờ biên dịch, "
                  "affinity, độ phân giải timer và mã băm tệp. `quality.json` lưu kết quả đối chiếu.",
                  "- `summary.csv`, `comparison.csv`, `fastest.csv` và `superlinear.csv` giữ số liệu "
                  "đầy đủ độ chính xác. `tables/` và `tables.tex` chứa bảng báo cáo. "
                  "`figures/` có PDF vector và PNG 300 DPI. `logs/` chứa log dựng và kiểm thử.",
                  "- Runner, phần tổng hợp và hai thay đổi tái sử dụng nằm trong "
                  "`scripts/run_a1_final_unified.py`, `scripts/summarize_a1_final_unified.py`, "
                  "`scripts/run_a1_official.py` và `scripts/run_a1_mpi_extended.py`.",
                  "", f"Lịch đo xáo trộn độc lập 102 cấu hình ở mỗi vòng bằng seed {run.SEED}. "
                  f"Pilot dùng seed {run.SEED + 1}. Q1 và Q3 dùng nội suy tuyến tính theo chỉ số "
                  "từ 0 đến n − 1. Độ lệch chuẩn dùng mẫu số n − 1. Khi trung vị bằng nhau, "
                  "`fastest.csv` ưu tiên p nhỏ hơn trong cùng phiên bản. "
                  "`tables.tex` dùng các gói `float` và `booktabs`.",
                  "", "Chạy từ thư mục gốc trên máy thực nghiệm với GCC UCRT64, mingw32-make, "
                  "MS-MPI, Python, psutil và Matplotlib.", "", "```powershell",
                  "python -B scripts/run_a1_final_unified.py",
                  f"python -B scripts/summarize_a1_final_unified.py results/{source.name}",
                  "```", "",
                  "Khi tái đo, dùng thư mục mới do runner in ra làm đối số cho lệnh tổng hợp. "
                  "Các bài kiểm thử và kiểm tra bản xuất dùng lệnh được ghi tại `logs/verification.log`."])
    (source / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def figures(summary, out, runs):
    out.mkdir(exist_ok=True)
    specs = (
        ("A1_Thoi_gian", "Thời gian tính toán của OpenMP Reduction và MPI", "Thời gian (ms)", COMPUTE, PARALLEL),
        ("A1_Tang_toc", "Hệ số tăng tốc của OpenMP Reduction và MPI", "Tăng tốc so với tuần tự", "s_seq", PARALLEL),
        ("A1_MPI_Reduce", "Thời gian trong MPI_Reduce tại tiến trình gốc", "Thời gian (ms)", COMM, ("mpi",)),
        ("A1_Hieu_suat", "Hiệu suất của OpenMP Reduction và MPI", "Hiệu suất so với tuần tự", "e_seq", PARALLEL),
        ("A1_Cong_don", "Thời gian tính toán của ba phương án cộng dồn", "Thời gian (ms)", COMPUTE, OMP),
    )
    for name, title, ylabel, metric, variants in specs:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained", facecolor="white")
        fig.suptitle(title, fontsize=13)
        for ax, n in zip(axes, run.SIZES, strict=True):
            ax.set_title(size_label(n))
            base = summary[n, "seq", 1][COMPUTE]
            for variant in variants:
                rows = [summary[n, variant, p] for p in run.WORKERS]
                y = [r[metric] for r in rows]
                if metric in (COMPUTE, COMM):
                    prefix = metric.removesuffix("_median_ms")
                    low, high = ([r[f"{prefix}_{q}_ms"] for r in rows] for q in ("q1", "q3"))
                else:
                    low, high = ([base / r[f"t_compute_{q}_ms"] /
                                  (r["p"] if metric == "e_seq" else 1) for r in rows] for q in ("q3", "q1"))
                color, marker, label = STYLES[variant]
                ax.errorbar(run.WORKERS, y, yerr=[[v-l for v,l in zip(y, low)],
                            [h-v for h,v in zip(high, y)]], capsize=2.5, color=color, marker=marker,
                            markersize=4.5, linewidth=1.4,
                            label="Reduction" if variants == OMP and variant == "omp_reduction" else label)
            if metric in ("s_seq", "e_seq"):
                ax.axhline(1, color="#666666", linestyle="--", linewidth=0.9,
                           label="Mốc tuần tự" if metric == "s_seq" else "Hiệu suất 1")
            ax.set(xticks=run.WORKERS, ylim=(0, None), ylabel=ylabel,
                   xlabel="Số tiến trình" if metric == COMM else
                   "Số luồng" if variants == OMP else "Số luồng hoặc tiến trình")
            ax.grid(axis="y", color="#dedede", linewidth=0.6)
        note = ("Trung vị và khoảng Q1–Q3, quy đổi theo trung vị tuần tự cố định"
                if metric in ("s_seq", "e_seq") else f"Trung vị và khoảng Q1–Q3 từ {runs} lượt đo mỗi cấu hình")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, title=note, loc="outside lower center",
                   ncols=len(labels), frameon=False, fontsize=9)
        with plt.rc_context({"pdf.fonttype": 42}):
            for ext in ("pdf", "png"):
                fig.savefig(out / f"{name}.{ext}", dpi=300, facecolor="white")
        plt.close(fig)


def compare_previous(source, summary, runs, previous_source):
    require(previous_source.resolve() != source.resolve(), "Comparison needs a distinct previous run")
    previous_runs = read_json(previous_source / "metadata.json").get("runs_per_configuration", 21)
    previous_groups = audit(previous_source, read_json(previous_source / "quality.json"), previous_runs)
    previous = summarize(previous_groups, previous_runs)
    rows = []
    for key, current in summary.items():
        old = previous[key]
        row = {field: current[field] for field in ("n", "variant", "p")}
        row.update(current_runs=runs, previous_runs=previous_runs, previous_batch=previous_source.name)
        for metric in ("t_init_median_ms", COMPUTE, TOTAL, COMM, "bandwidth_median_gbps"):
            new_value, old_value = current[metric], old[metric]
            row[f"current_{metric}"] = new_value
            row[f"previous_{metric}"] = old_value
            row[f"change_pct_{metric}"] = 100 * (new_value / old_value - 1) if old_value else ""
        rows.append(row)
    save_csv(source / "previous_comparison.csv", rows)
    official.write_json(source / "previous_comparison.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--previous", type=Path, help="Read-only comparison with another unified A1 run")
    args = parser.parse_args()
    source = args.source
    quality = read_json(source / "quality.json")
    runs = read_json(source / "metadata.json").get("runs_per_configuration", 21)
    groups = audit(source, quality, runs)
    summary = summarize(groups, runs)
    best = winners(summary)
    save_csv(source / "summary.csv", list(summary.values()))
    official.write_json(source / "summary.json", list(summary.values()))
    audit_statistics(source, groups)
    save_csv(source / "comparison.csv", comparisons(summary))
    save_csv(source / "fastest.csv", best)
    tables(summary, best, source)
    audit_tables(source)
    figures(summary, source / "figures", runs)
    above = superlinear(summary, groups)
    columns = ["n", "variant", "p", "baseline", "kind", "efficiency", "round_median", "round_q1", "round_q3",
               "rounds_above_one", "first_half_median", "final_half_median"]
    run.bench.write_csv_rows(source / "superlinear.csv", columns, above)
    readme(source, quality, summary, best, above, runs)
    if args.previous:
        compare_previous(source, summary, runs, args.previous)
    quality.update(status="OK", raw_log_reconciliation="PASS", independent_statistics="PASS",
                   exact_input_reference="PASS", report_csv_latex_reconciliation="PASS",
                   efficiency_over_one=len(above),
                   report_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    official.write_json(source / "quality.json", quality)


if __name__ == "__main__":
    main()
