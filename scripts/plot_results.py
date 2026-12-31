#!/usr/bin/env python3
"""Plot measured A1 dot-product or A2 K-means (E05-E16, E18) results from CSV files.

@spec docs/interface_contract.md (§6.2, §8)
Usage: python scripts/plot_results.py
       python scripts/plot_results.py --a1-dir <a1-dir> --a1-output <out-dir>
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import run_benchmarks as rb  # noqa: E402
import summarize_a1 as a1  # noqa: E402

Row = Dict[str, str]

KEY_COLUMNS = rb.A2_SUMMARY_COLUMNS[:15]

# Fixed order and colour per variant on every figure (checked for colour-blind separation).
VARIANT_COLORS = {
    "seq": "#257de0",
    "seq_simd": "#f47230",
    "omp_critical": "#00b894",
    "omp_atomic": "#f2a600",
    "omp_thread_local": "#6a4ce2",
    "omp_fused_padded_simd": "#008a17",
    "mpi": "#d62728",
}
VARIANT_MARKERS = dict(zip(VARIANT_COLORS, ("o", "s", "v", "P", "^", "D", "X")))
REFERENCE_COLOR = "#666666"
X_LABELS = {"n": "Số điểm N", "d": "Số chiều D", "k": "Số cụm K"}
SCHEDULES = ("static", "dynamic", "guided")
INITS = ("forgy", "kmeanspp")
INIT_STYLES = {
    "forgy": {"color": "#666666", "marker": "o", "linestyle": "--", "label": "Forgy"},
    "kmeanspp": {"color": "#ec4647", "marker": "s", "linestyle": "-", "label": "K-means++"},
}

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_rows(path: Path) -> List[Row]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _index_by_key(rows: Sequence[Row], name: str) -> Dict[tuple, Row]:
    index: Dict[tuple, Row] = {}
    for r in rows:
        key = tuple(r[c] for c in KEY_COLUMNS)
        if key in index:
            raise ValueError(f"{name}: duplicate row {key}")
        index[key] = r
    return index


def check_summary_matches_raw(summary: Sequence[Row], raw: Sequence[Row]) -> None:
    """Refuse to plot a summary that was not rebuilt after the last benchmark run."""
    columns = list(rb.A2_SUMMARY_COLUMNS)
    if any(list(r) != columns for r in summary):
        raise ValueError("summary columns differ from run_benchmarks.A2_SUMMARY_COLUMNS")
    have = _index_by_key(summary, "summary")
    want = _index_by_key(rb.build_a2_summary(raw), "rebuilt from raw")
    if have.keys() != want.keys():
        raise ValueError(
            f"summary rows differ from raw: missing {sorted(want.keys() - have.keys())[:3]}, "
            f"extra {sorted(have.keys() - want.keys())[:3]}"
        )
    for key, row in have.items():
        for c in columns:
            expected = str(want[key].get(c, ""))
            if row[c] != expected:
                raise ValueError(f"summary is stale: {key} {c} = {row[c]!r}, raw gives {expected!r}")


def select(summary: Sequence[Row], exp_id: str, **filters: str) -> List[Row]:
    rows = [
        r for r in summary
        if r["exp_id"] == exp_id and all(r[c] == v for c, v in filters.items())
    ]
    if not rows:
        raise ValueError(f"{exp_id}: no rows match {filters}")
    bad = [r for r in rows if r["status"] != "OK"]
    if bad:
        raise ValueError(f"{exp_id}: {bad[0]['variant']} has status {bad[0]['status']}")
    return rows


def series(rows: Sequence[Row], x_col: str, order=tuple(VARIANT_COLORS)) -> Dict[str, List[Row]]:
    """Group rows by variant, sorted by x. Each variant may have one row per x."""
    out: Dict[str, List[Row]] = {}
    for variant in sorted({r["variant"] for r in rows}, key=order.index):
        group = sorted((r for r in rows if r["variant"] == variant), key=lambda r: int(r[x_col]))
        if len({r[x_col] for r in group}) != len(group):
            raise ValueError(f"{variant}: more than one row per {x_col}; filter the rows first")
        out[variant] = group
    return out


def _num(rows: Sequence[Row], column: str) -> List[float]:
    return [float(r[column]) for r in rows]


def spread(rows: Sequence[Row]) -> List[List[float]]:
    """errorbar() wants distances from the median, not the min and max themselves."""
    median = _num(rows, "t_compute_median_ms")
    return [
        [m - low for m, low in zip(median, _num(rows, "t_compute_min_ms"))],
        [high - m for m, high in zip(median, _num(rows, "t_compute_max_ms"))],
    ]


def _style(variant: str) -> dict:
    return {
        "color": VARIANT_COLORS[variant],
        "marker": VARIANT_MARKERS[variant],
        "markersize": 7,
        "linewidth": 2,
        "label": variant,
    }


def _figure(ncols: int, title: str, rows: Sequence[Row]):
    fig, axes = plt.subplots(1, ncols, figsize=(5.8 * ncols, 5.0), layout="constrained", squeeze=False)
    fig.suptitle(f"{title} (máy {rows[0]['machine_id']})")
    return fig, list(axes[0])


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _legend_below(fig, handles, labels=None, ncols: int = 3) -> None:
    labels = labels or [h.get_label() for h in handles]
    fig.legend(handles, labels, loc="outside lower center", ncols=ncols, frameon=False)


def plot_e18_scaling(summary: Sequence[Row], out_dir: Path) -> Path:
    rows = select(summary, "E18")
    ks = sorted({int(r["k"]) for r in rows})
    variants = ("omp_thread_local", "omp_fused_padded_simd", "mpi")
    fig, axes = _figure(len(ks), "E18: đối chiếu MPI và OpenMP (N = 1M, D = 18, 20 vòng)", rows)
    for ax, k_val in zip(axes, ks):
        k_rows = [r for r in rows if int(r["k"]) == k_val]
        seq_ms = float(select(k_rows, "E18", variant="seq")[0]["t_compute_median_ms"])
        ps = sorted({int(r["threads"]) for r in k_rows if r["variant"] in variants})
        ax.axhline(seq_ms, linestyle="--", linewidth=1.8, color=VARIANT_COLORS["seq"], label="seq (p=1)")
        for variant in variants:
            group = sorted((r for r in k_rows if r["variant"] == variant), key=lambda r: int(r["threads"]))
            ax.errorbar(_num(group, "threads"), _num(group, "t_compute_median_ms"),
                        yerr=spread(group), capsize=3, **_style(variant))
        ax.set_title(f"K = {k_val}")
        ax.set_xlabel("Số luồng / tiến trình p")
        ax.set_ylabel("t_compute (ms), thanh sai số min–max")
        ax.set_xticks(ps)
        ax.set_ylim(bottom=0)
    _legend_below(fig, axes[0].get_legend_handles_labels()[0], ncols=4)
    return _save(fig, Path(out_dir) / "a2_e18_mpi_vs_omp.png")


def plot_e18_overhead(summary: Sequence[Row], out_dir: Path) -> Path:
    rows = select(summary, "E18")
    ks = sorted({int(r["k"]) for r in rows})
    ps = sorted({int(r["threads"]) for r in rows if r["variant"] == "mpi"})
    fig, (ax_c, ax_r) = _figure(2, "E18: chi phí truyền thông MPI và bộ nhớ Peak RSS", rows)

    k_colors = {32: "#f47230", 128: VARIANT_COLORS["mpi"]}
    for idx, k_val in enumerate(ks):
        group = sorted(select(rows, "E18", variant="mpi", k=str(k_val)), key=lambda r: int(r["threads"]))
        offset = (idx - (len(ks) - 1) / 2) * 0.36
        drawn = ax_c.bar([i + offset for i in range(len(ps))], _num(group, "t_comm_median_ms"), 0.35,
                         color=k_colors.get(k_val, VARIANT_COLORS["mpi"]), edgecolor="white", label=f"K = {k_val}")
        ax_c.bar_label(drawn, fmt="%.1f", padding=2, fontsize=8)
    ax_c.set_xticks(range(len(ps)), [str(p) for p in ps])
    ax_c.set_xlabel("Số tiến trình MPI (p)")
    ax_c.set_ylabel("t_comm median (ms)")
    ax_c.set_title("Thời gian truyền thông MPI_Allreduce")
    ax_c.margins(y=0.14)
    ax_c.legend(loc="upper left", frameon=False)

    k_ref = str(max(ks))
    rss_rows = [r for r in rows if r["k"] == k_ref]
    seq_rss = float(select(rss_rows, "E18", variant="seq")[0]["peak_rss_max_mib"])
    ax_r.axhline(seq_rss, linestyle="--", linewidth=1.6, color=VARIANT_COLORS["seq"], label="seq (p=1)")
    rss_variants = ("omp_thread_local", "omp_fused_padded_simd", "mpi")
    width = 0.26
    for i, variant in enumerate(rss_variants):
        group = sorted((r for r in rss_rows if r["variant"] == variant), key=lambda r: int(r["threads"]))
        drawn = ax_r.bar([j + (i - 1) * width for j in range(len(ps))], _num(group, "peak_rss_max_mib"),
                         width - 0.01, color=VARIANT_COLORS[variant], edgecolor="white", label=variant)
        if variant == "mpi":
            ax_r.bar_label(drawn, fmt="%.0f", padding=2, fontsize=8)
    ax_r.set_xticks(range(len(ps)), [str(p) for p in ps])
    ax_r.set_xlabel("Số luồng / tiến trình p")
    ax_r.set_ylabel("Peak RSS lớn nhất (MiB)")
    ax_r.set_title(f"Bộ nhớ đỉnh (K = {k_ref})")
    ax_r.margins(y=0.14)
    ax_r.legend(loc="upper left", frameon=False, fontsize=9)
    return _save(fig, Path(out_dir) / "a2_e18_mpi_comm_rss.png")


def plot_scaling(summary: Sequence[Row], out_dir: Path) -> Path:
    rows = select(summary, "E05")
    lines = series([r for r in rows if r["variant"].startswith("omp_")], "threads")
    simd = float(select(summary, "E05", variant="seq_simd")[0]["speedup_vs_seq_median"])
    fig, (ax_s, ax_e) = _figure(2, "E05: mở rộng theo số luồng, N = 5M, D = 18, K = 32", rows)
    threads = sorted({int(r["threads"]) for g in lines.values() for r in g})
    ax_s.plot(threads, threads, "--", color=REFERENCE_COLOR, label="lý tưởng")
    ax_e.axhline(1.0, linestyle="--", color=REFERENCE_COLOR)
    ax_s.axhline(simd, linestyle=":", linewidth=2, color=VARIANT_COLORS["seq_simd"], label="seq_simd (1 luồng)")
    ax_e.axhline(simd, linestyle=":", linewidth=2, color=VARIANT_COLORS["seq_simd"])
    for variant, group in lines.items():
        ax_s.plot(_num(group, "threads"), _num(group, "speedup_vs_seq_median"), **_style(variant))
        ax_e.plot(_num(group, "threads"), _num(group, "efficiency_vs_seq_median"), **_style(variant))
    ax_s.set_ylabel("Speedup so với seq (lần)")
    ax_e.set_ylabel("Efficiency = speedup / p")
    for ax in (ax_s, ax_e):
        ax.set_xlabel("Số luồng p")
        ax.set_xticks(threads)
        ax.set_ylim(bottom=0)  # no upper clamp: SIMD pushes efficiency above 1
    _legend_below(fig, ax_s.get_legend_handles_labels()[0], ncols=4)
    return _save(fig, Path(out_dir) / "a2_e05_scaling.png")


def plot_contention(summary: Sequence[Row], out_dir: Path) -> Path:
    all_rows = {e: select(summary, e) for e in ("E06", "E07")}
    fig, axes = _figure(2, "E06/E07: thời gian từng pha theo cách xử lý tranh chấp", all_rows["E06"])
    for ax, (exp_id, rows), size in zip(axes, all_rows.items(), ("N = 100k", "N = 1M")):
        bars = [group[0] for group in series(rows, "threads").values()]
        x = range(len(bars))
        colors = [VARIANT_COLORS[r["variant"]] for r in bars]
        assign = _num(bars, "t_assign_median_ms")
        update = _num(bars, "t_update_median_ms")
        compute = _num(bars, "t_compute_median_ms")
        ax.bar(x, assign, color=colors, edgecolor="white")
        ax.bar(x, update, bottom=assign, color=colors, alpha=0.45, hatch="///", edgecolor="white")
        # Medians of the phases need not add up to the median of the total, so mark it separately.
        ax.scatter(x, compute, marker="_", s=700, linewidths=2.5, color="black", zorder=3)
        for i, (a, u, c) in enumerate(zip(assign, update, compute)):
            ax.annotate(f"{c:.0f}", (i, max(a + u, c)), xytext=(0, 5), textcoords="offset points", ha="center")
        ax.set_xticks(x, [f"{r['variant']} (p={r['threads']})" for r in bars], rotation=30, ha="right", fontsize=9)
        ax.set_title(f"{exp_id}: {size}")
        ax.set_ylabel("Thời gian (ms)")
        ax.margins(y=0.1)
    _legend_below(fig, [
        Patch(facecolor="#999999", label="t_assign (median)"),
        Patch(facecolor="#999999", alpha=0.45, hatch="///", label="t_update (median)"),
        Line2D([], [], color="black", marker="_", markersize=14, markeredgewidth=2.5, linestyle="",
               label="t_compute (median, số trên cột, ms)"),
    ])
    return _save(fig, Path(out_dir) / "a2_e06_e07_contention.png")


def plot_schedule(summary: Sequence[Row], out_dir: Path) -> Path:
    rows = select(summary, "E08")
    datasets = sorted({r["dataset"] for r in rows}, reverse=True)  # uniform before skewed
    variants = ("omp_thread_local", "omp_fused_padded_simd")
    fig, axes = _figure(len(datasets), "E08: lịch chia việc OpenMP, N = 1M, K = 32, p tối ưu", rows)
    top = max(_num([r for r in rows if r["variant"] in variants], "t_compute_max_ms"))
    for ax, dataset in zip(axes, datasets):
        for offset, variant in zip((-0.2, 0.2), variants):
            bars = [select(summary, "E08", dataset=dataset, variant=variant, schedule=s)[0] for s in SCHEDULES]
            drawn = ax.bar(
                [i + offset for i in range(len(SCHEDULES))], _num(bars, "t_compute_median_ms"), 0.38,
                yerr=spread(bars), capsize=3, color=VARIANT_COLORS[variant], label=variant,
            )
            ax.bar_label(drawn, fmt="%.0f", padding=2, fontsize=9)
        ax.set_xticks(range(len(SCHEDULES)), ["static", "dynamic(1024)", "guided(1024)"])
        ax.set_ylim(0, top * 1.12)
        ax.set_title("Dữ liệu lệch (skewed)" if "skewed" in dataset else "Dữ liệu đều (uniform)")
        ax.set_ylabel("t_compute (ms), thanh sai số min–max")
    _legend_below(fig, axes[0].get_legend_handles_labels()[0])
    return _save(fig, Path(out_dir) / "a2_e08_schedule.png")


def _sweep(summary: Sequence[Row], exp_ids: tuple, x_col: str, title: str, out_path: Path) -> Path:
    rows = [r for e in exp_ids for r in select(summary, e)]
    xs = sorted({int(r[x_col]) for r in rows})
    fig, (ax_t, ax_s) = _figure(2, title, rows)
    for variant, group in series(rows, x_col).items():
        at = [xs.index(int(r[x_col])) for r in group]
        ax_t.errorbar(at, _num(group, "t_compute_median_ms"), yerr=spread(group), capsize=3, **_style(variant))
        ax_s.plot(at, _num(group, "speedup_vs_seq_median"), **_style(variant))
    ax_t.set_ylabel("t_compute (ms), thanh sai số min–max")
    ax_s.set_ylabel("Speedup so với seq (lần)")
    for ax in (ax_t, ax_s):
        ax.set_xlabel(X_LABELS[x_col])
        ax.set_xticks(range(len(xs)), [f"{x:,}" for x in xs])
        ax.set_ylim(bottom=0)
    _legend_below(fig, ax_s.get_legend_handles_labels()[0], ncols=4)
    return _save(fig, out_path)


def plot_sweep_n(summary: Sequence[Row], out_dir: Path) -> Path:
    return _sweep(summary, ("E09", "E10", "E11"), "n",
                  "E09–E11: ảnh hưởng của N (D = 18, K = 32)", Path(out_dir) / "a2_e09_e11_n.png")


def plot_sweep_d(summary: Sequence[Row], out_dir: Path) -> Path:
    return _sweep(summary, ("E12",), "d",
                  "E12: ảnh hưởng của D (N = 1M, K = 32)", Path(out_dir) / "a2_e12_d.png")


def plot_sweep_k(summary: Sequence[Row], out_dir: Path) -> Path:
    return _sweep(summary, ("E13",), "k",
                  "E13: ảnh hưởng của K (N = 1M, D = 18)", Path(out_dir) / "a2_e13_k.png")


def plot_sweep_d_synth(summary: Sequence[Row], out_dir: Path) -> Path:
    return _sweep(summary, ("E16",), "d",
                  "E16: D lớn trên dữ liệu tổng hợp (N = 1M, K = 32)",
                  Path(out_dir) / "a2_e16_d_synthetic.png")


def plot_rss(summary: Sequence[Row], out_dir: Path) -> Path:
    panels = ((("E09", "E10", "E11"), "n"), (("E12",), "d"), (("E13",), "k"))
    fig, axes = _figure(3, "Peak RSS theo N, D, K", select(summary, "E09"))
    handles: Dict[str, Patch] = {}
    for ax, (exp_ids, x_col) in zip(axes, panels):
        rows = [r for e in exp_ids for r in select(summary, e)]
        xs = sorted({int(r[x_col]) for r in rows})
        lines = series(rows, x_col)
        width = 0.8 / len(lines)
        for i, (variant, group) in enumerate(lines.items()):
            offset = (i - (len(lines) - 1) / 2) * width
            ax.bar([xs.index(int(r[x_col])) + offset for r in group], _num(group, "peak_rss_max_mib"),
                   width, color=VARIANT_COLORS[variant], edgecolor="white")
            handles[variant] = Patch(facecolor=VARIANT_COLORS[variant], label=variant)
        for i, x in enumerate(xs):
            peak = max(_num([r for r in rows if int(r[x_col]) == x], "peak_rss_max_mib"))
            ax.annotate(f"{peak:.0f}", (i, peak), xytext=(0, 3), textcoords="offset points", ha="center")
        ax.set_xticks(range(len(xs)), [f"{x:,}" for x in xs])
        ax.set_xlabel(X_LABELS[x_col])
        ax.set_ylabel("Peak RSS lớn nhất (MiB)")
        ax.margins(y=0.1)
    _legend_below(fig, list(handles.values()), ncols=4)
    return _save(fig, Path(out_dir) / "a2_peak_rss.png")


def _only(rows: Sequence[Row], what: str) -> Row:
    if len(rows) != 1:
        raise ValueError(f"E14: expected one row for {what}, found {len(rows)}")
    return rows[0]


def init_cases(summary: Sequence[Row]) -> List[dict]:
    """k-means++ initialisation time per (N, K): sequential, parallel p=1, parallel p>1."""
    rows = select(summary, "E14")
    cases = []
    for n, k in sorted({(int(r["n"]), int(r["k"])) for r in rows}):
        group = [r for r in rows if (int(r["n"]), int(r["k"])) == (n, k)]
        parallel = [r for r in group if r["init_parallel"] == "1"]
        seq = _only([r for r in group if r["variant"] == "seq"], f"seq N={n} K={k}")
        par1 = _only([r for r in parallel if r["threads"] == "1"], f"parallel p=1 N={n} K={k}")
        par = _only([r for r in parallel if int(r["threads"]) > 1], f"parallel p>1 N={n} K={k}")
        cases.append({
            "n": n, "k": k, "p": int(par["threads"]), "machine_id": seq["machine_id"],
            "seq_ms": float(seq["t_init_median_ms"]),
            "par1_ms": float(par1["t_init_median_ms"]),
            "par_ms": float(par["t_init_median_ms"]),
        })
    return cases


def plot_init(summary: Sequence[Row], out_dir: Path) -> Path:
    cases = init_cases(summary)
    sizes = sorted({c["n"] for c in cases})
    # One panel per N: t_init spans two orders of magnitude.
    fig, axes = _figure(len(sizes), "E14: thời gian khởi tạo K-means++", cases)
    p = cases[0]["p"]
    bars = (
        ("seq_ms", "seq", {"color": VARIANT_COLORS["seq"]}),
        ("par1_ms", "song song, p = 1", {"color": VARIANT_COLORS["omp_thread_local"], "alpha": 0.45, "hatch": "///"}),
        ("par_ms", f"song song, p = {p}", {"color": VARIANT_COLORS["omp_thread_local"]}),
    )
    for ax, n in zip(axes, sizes):
        group = [c for c in cases if c["n"] == n]
        for i, (key, label, style) in enumerate(bars):
            drawn = ax.bar([x + (i - 1) * 0.27 for x in range(len(group))], [c[key] for c in group],
                           0.26, edgecolor="white", label=label, **style)
            texts = [
                f"{c[key]:.0f}" + (f"\n×{c['seq_ms'] / c[key]:.1f}" if key == "par_ms" else "")
                for c in group
            ]
            ax.bar_label(drawn, labels=texts, padding=2, fontsize=9)
        ax.set_xticks(range(len(group)), [f"K = {c['k']}" for c in group])
        ax.set_title(f"N = {n:,}")
        ax.set_ylabel("t_init (ms); ×: nhanh hơn seq")
        ax.margins(y=0.18)
    _legend_below(fig, axes[0].get_legend_handles_labels()[0])
    return _save(fig, Path(out_dir) / "a2_e14_init.png")


def e15_runs(raw: Sequence[Row], variant: str) -> Dict[tuple, Row]:
    """First measured repeat of every (init_method, seed) in E15."""
    runs: Dict[tuple, Row] = {}
    wanted = ("E15", variant, "0", "OK", "1")
    for r in raw:
        if (r["exp_id"], r["variant"], r["is_warmup"], r["status"], r["run_idx"]) != wanted:
            continue
        key = (r["init_method"], int(r["seed"]))
        if key in runs:
            raise ValueError(f"E15: duplicate run {variant} {key}")
        runs[key] = r
    if not runs:
        raise ValueError(f"E15: no OK runs for {variant}")
    return runs


def load_sse_curves(sse_dir: Path, variant: str = "seq") -> Dict[tuple, List[float]]:
    """SSE per iteration for every (init_method, seed), first repeat only."""
    points: Dict[tuple, Dict[int, float]] = {}
    for path in sorted(Path(sse_dir).glob("*.csv")):
        for r in load_rows(path):
            if (r["exp_id"], r["variant"], r["run_idx"]) != ("E15", variant, "1"):
                continue
            key = (r["init_method"], int(r["seed"]))
            iteration = int(r["iter"])
            curve = points.setdefault(key, {})
            if iteration in curve:
                raise ValueError(f"E15: duplicate SSE point {key} iter {iteration} in {path.name}")
            curve[iteration] = float(r["sse"])
    if not points:
        raise ValueError(f"E15: no SSE log for {variant} in {sse_dir}")
    return {key: [curve[i] for i in sorted(curve)] for key, curve in points.items()}


def plot_sse(sse_dir: Path, out_dir: Path, machine_id: str = "a2_i5_13420h") -> Path:
    curves = load_sse_curves(sse_dir)
    seeds = sorted({seed for _, seed in curves})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    fig.suptitle(f"E15: SSE theo vòng lặp, N = 1M, K = 32, seq (máy {machine_id})")
    panels = list(axes.flat)
    for ax, seed in zip(panels, seeds):
        for init in INITS:
            sse = curves[(init, seed)]
            style = dict(INIT_STYLES[init], markevery=[len(sse) - 1])  # mark where it stopped
            ax.plot(range(1, len(sse) + 1), [v / 1e6 for v in sse], linewidth=2, markersize=7, **style)
        ax.set_title(f"seed {seed}")
        ax.set_xlabel("Vòng lặp")
        ax.set_ylabel("SSE (×10⁶)")
    for ax in panels[len(seeds):]:
        ax.axis("off")
    panels[-1].legend(*panels[0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=13)
    return _save(fig, Path(out_dir) / "a2_e15_sse.png")


def plot_convergence(raw: Sequence[Row], out_dir: Path) -> Path:
    runs = e15_runs(raw, "seq")
    fused = e15_runs(raw, "omp_fused_padded_simd")
    seeds = sorted({seed for _, seed in runs})
    for key in [(init, seed) for init in INITS for seed in seeds]:
        a, b = runs.get(key), fused.get(key)
        if a is None or b is None:
            raise ValueError(f"E15: missing run for {key}")
        if (a["iters_done"], a["converged"]) != (b["iters_done"], b["converged"]):
            raise ValueError(f"E15: seq and omp_fused_padded_simd stop differently for {key}")
    first = runs[("forgy", seeds[0])]
    fig, (ax_i, ax_s) = _figure(2, "E15: số vòng dừng và SSE cuối theo seed", [first])
    max_iter = int(first["max_iter"])
    ax_i.axhline(max_iter, linestyle=":", color="black", linewidth=1)
    for offset, init in zip((-0.2, 0.2), INITS):
        group = [runs[(init, seed)] for seed in seeds]
        color = INIT_STYLES[init]["color"]
        at = [i + offset for i in range(len(seeds))]
        drawn = ax_i.bar(at, [int(r["iters_done"]) for r in group], 0.38, color=color, edgecolor="white")
        ax_i.bar_label(drawn, labels=[
            r["iters_done"] + ("" if r["converged"] == "1" else "*") for r in group
        ], padding=2, fontsize=10)
        for x, r in zip(at, group):
            done = r["converged"] == "1"
            ax_s.plot(x, float(r["final_sse"]) / 1e6, marker="o" if done else "X", markersize=11,
                      linestyle="", color=color)
    ax_i.set_ylabel("Số vòng đã chạy")
    ax_i.set_title(f"* = chưa hội tụ (chạm max_iter = {max_iter})", fontsize=11)
    ax_i.set_ylim(0, max_iter * 1.15)
    ax_s.set_ylabel("SSE cuối (×10⁶), thấp hơn là tốt hơn")
    for ax in (ax_i, ax_s):
        ax.set_xticks(range(len(seeds)), [f"seed {s}" for s in seeds])
    _legend_below(fig, [
        Patch(facecolor=INIT_STYLES["forgy"]["color"], label="Forgy"),
        Patch(facecolor=INIT_STYLES["kmeanspp"]["color"], label="K-means++"),
        Line2D([], [], color="black", marker="o", linestyle="", label="hội tụ (converged = 1)"),
        Line2D([], [], color="black", marker="X", markersize=9, linestyle="", label="chưa hội tụ (converged = 0)"),
    ], ncols=4)
    return _save(fig, Path(out_dir) / "a2_e15_convergence.png")


def _cell(value: str, digits) -> str:
    if digits is None:
        return value
    return "-" if value == "" else f"{float(value):.{digits}f}"


def _markdown(title: str, header: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    lines = [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(cells) + " |" for cells in body]
    return "\n".join(lines) + "\n"


def _table(title: str, rows: Sequence[Row], columns: Sequence[tuple]) -> str:
    return _markdown(
        title,
        [header for header, _, _ in columns],
        [[_cell(r[column], digits) for _, column, digits in columns] for r in rows],
    )


VARIANT_COLUMNS = (("exp", "exp_id", None), ("variant", "variant", None), ("p", "threads", None))
SIZE_COLUMNS = (("N", "n", None), ("D", "d", None), ("K", "k", None))
TIME_COLUMNS = (
    ("t_compute median (ms)", "t_compute_median_ms", 1),
    ("min", "t_compute_min_ms", 1),
    ("max", "t_compute_max_ms", 1),
    ("IQR", "t_compute_iqr_ms", 1),
    ("std", "t_compute_std_ms", 1),
)
SPEEDUP_COLUMNS = (
    ("speedup/seq", "speedup_vs_seq_median", 2),
    ("speedup/seq_simd", "speedup_vs_seq_simd_median", 2),
)
RESOURCE_COLUMNS = (("t_io (ms)", "t_io_median_ms", 1), ("Peak RSS (MiB)", "peak_rss_max_mib", 1))


def _perf_tables(summary: Sequence[Row]) -> List[str]:
    sweep = [r for e in ("E09", "E10", "E11", "E12", "E13") for r in select(summary, e)]
    return [
        _table("E05: mở rộng theo số luồng", select(summary, "E05"),
               VARIANT_COLUMNS + TIME_COLUMNS + SPEEDUP_COLUMNS
               + (("efficiency", "efficiency_vs_seq_median", 2),)),
        _table("E06, E07: xử lý tranh chấp", select(summary, "E06") + select(summary, "E07"),
               VARIANT_COLUMNS + SIZE_COLUMNS[:1]
               + (("t_assign (ms)", "t_assign_median_ms", 1), ("t_update (ms)", "t_update_median_ms", 1))
               + TIME_COLUMNS + SPEEDUP_COLUMNS[:1]),
        _table("E08: lịch chia việc", select(summary, "E08"),
               (("dataset", "dataset", None),) + VARIANT_COLUMNS + (("schedule", "schedule", None),)
               + TIME_COLUMNS + SPEEDUP_COLUMNS[:1]),
        _table("E09–E13: N, D, K và tài nguyên", sweep,
               VARIANT_COLUMNS + SIZE_COLUMNS + TIME_COLUMNS + SPEEDUP_COLUMNS + RESOURCE_COLUMNS),
        _table("E16: D lớn, dữ liệu tổng hợp", select(summary, "E16"),
               VARIANT_COLUMNS + SIZE_COLUMNS + TIME_COLUMNS + SPEEDUP_COLUMNS + RESOURCE_COLUMNS),
    ]


def _init_table(summary: Sequence[Row]) -> str:
    cases = init_cases(summary)
    p = cases[0]["p"]
    return _markdown(
        "E14: khởi tạo K-means++ (t_init median, ms)",
        ["N", "K", "seq", "song song p=1", f"song song p={p}", "speedup p=1", f"speedup p={p}"],
        [[str(c["n"]), str(c["k"]), f"{c['seq_ms']:.1f}", f"{c['par1_ms']:.1f}", f"{c['par_ms']:.1f}",
          f"{c['seq_ms'] / c['par1_ms']:.2f}", f"{c['seq_ms'] / c['par_ms']:.2f}"] for c in cases],
    )


def _convergence_table(raw: Sequence[Row]) -> str:
    by_variant = {v: e15_runs(raw, v) for v in ("seq", "omp_fused_padded_simd")}
    body = []
    for key in sorted(by_variant["seq"]):
        for variant, runs in by_variant.items():
            r = runs[key]
            body.append([key[0], str(key[1]), variant, r["iters_done"],
                         "1" if r["converged"] == "1" else f"0 (chạm max_iter={r['max_iter']})",
                         f"{float(r['final_sse']):.1f}"])
    return _markdown("E15: hội tụ theo seed",
                     ["init", "seed", "variant", "số vòng", "converged", "SSE cuối"], body)


def _e18_table(summary: Sequence[Row]) -> str:
    cols = (
        VARIANT_COLUMNS
        + (("K", "k", None), ("t_comm (ms)", "t_comm_median_ms", 1))
        + TIME_COLUMNS
        + SPEEDUP_COLUMNS[:1]
        + (("efficiency", "efficiency_vs_seq_median", 2),)
        + RESOURCE_COLUMNS[1:]
    )
    return _table("E18: đối chiếu MPI và OpenMP (N = 1,000,000, D = 18, fixed_iter = 20)",
                  select(summary, "E18"), cols)


def write_tables(summary: Sequence[Row], raw: Sequence[Row], out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    head = (
        "# Bảng số liệu A2\n\n"
        "Sinh bởi `python scripts/plot_results.py` từ `results/`. Không sửa tay. "
        "Thời gian là median các lượt đo.\n"
    )
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(
            [head] + _perf_tables(summary) + [_init_table(summary), _convergence_table(raw), _e18_table(summary)]
        ))


A1_STYLES = {
    variant: dict(color=color, marker=marker, label=label, linewidth=1.8, markersize=5)
    for variant, color, marker, label in (
        ("seq", VARIANT_COLORS["seq"], "o", "Sequential"),
        ("seq_simd", VARIANT_COLORS["seq_simd"], "s", "Sequential SIMD"),
        ("omp_false_sharing", "#a63166", "^", "False Sharing"),
        ("omp_padded", "#00815f", "D", "Padded"),
        ("omp_reduction", "#5142af", "P", "OpenMP Reduction"),
        ("mpi", "#895516", "X", "MPI"),
    )
}
A1_COMPUTE = "t_compute_median_ms"
A1_SPEEDUP = "speedup_vs_seq_median"
A1_EFFICIENCY = "efficiency_pct"


def _a1_size(n):
    return f"{int(n) / 1_000_000:g}M"


def _a1_note(fig, text, ax=None, ncols=3):
    handles, labels = ax.get_legend_handles_labels() if ax is not None else ([], [])
    fig.legend(handles, labels, title=text, title_fontsize=10, fontsize=10,
               loc="outside lower center", ncols=ncols, frameon=False, alignment="left")


def _a1_worker_axis(ax, text="Số luồng p"):
    ax.set_xlabel(text)
    ax.set_xticks(a1.WORKERS)


def _a1_reference(ax, p, y, variant):
    style = A1_STYLES[variant]
    ax.plot([p[0], p[-1]], [y, y], linestyle="--", markevery=[0],
            **{**style, "label": f"{style['label']} (1 luồng)"})


def _a1_series(ax, rows, metric, *, iqr=False, label_workers=False):
    for variant, group in series(rows, "threads", a1.VARIANTS).items():
        x = _num(group, "threads")
        y = _num(group, metric)
        style = dict(A1_STYLES[variant])
        if label_workers:
            style["label"] += " (tiến trình)" if variant == "mpi" else " (luồng)"
        if iqr:
            prefix = metric.removesuffix("_median_ms")
            low, high = (_num(group, f"{prefix}_{q}_ms") for q in ("q1", "q3"))
            ax.errorbar(x, y, yerr=[[m - q for m, q in zip(y, low)],
                                   [q - m for m, q in zip(y, high)]],
                        capsize=3, **style)
        else:
            ax.plot(x, y, **style)


def _a1_scaling(rows, metric, title, ylabel, note):
    fig, axes = _figure(3, title, rows)
    for exp, ax in zip(a1.SWEEP, axes):
        subset = select(rows, exp)
        ax.set_title(f"{exp} · N = {_a1_size(subset[0]['n'])}")
        _a1_worker_axis(ax)
        _a1_series(ax, [r for r in subset if r["variant"] in a1.OMP], metric)
        if metric != A1_EFFICIENCY:
            for variant in ("seq", "seq_simd"):
                value = float(_only(select(subset, exp, variant=variant), variant)[metric])
                _a1_reference(ax, a1.WORKERS, value, variant)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel(ylabel)
    ymax = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(0, ymax)
    _a1_note(fig, note, axes[0])
    return fig


def _a1_by_size(rows):
    fig, ax = plt.subplots(figsize=(10.6, 5.8), layout="constrained")
    fig.suptitle("Ảnh hưởng của kích thước dữ liệu đến thời gian tính toán")
    fastest = a1.fastest(rows)
    sizes = sorted({int(row["n"]) for row in fastest})
    for index, variant in enumerate(a1.VARIANTS[:-1]):
        group = [r for r in fastest if r["variant"] == variant]
        x = [i + (index - 2) * 0.14 for i in range(len(sizes))]
        y = [r[A1_COMPUTE] for r in group]
        line, = ax.plot(x, y, linestyle="none", **A1_STYLES[variant])
        for x_val, y_val, row in zip(x, y, group):
            ax.annotate(f"p={row['threads']}", (x_val, y_val), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=9, color=line.get_color())
    ax.set_xticks(range(len(sizes)), [_a1_size(n) for n in sizes])
    ax.set_xlim(-0.45, len(sizes) - 0.55)
    ax.set_yscale("log")
    ax.set_xlabel("Số phần tử mỗi vector N")
    ax.set_ylabel("Median thời gian tính toán (ms, thang log)")
    _a1_note(fig, "Mỗi điểm dùng cấu hình có median thấp nhất của biến thể tại N tương ứng.", ax)
    return fig


def _a1_padding(rows):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4), layout="constrained")
    fig.suptitle("False Sharing và Padding ở hai kích thước dữ liệu")
    variants = a1.OMP[:2]
    paired = a1.pairs(rows, ("E01", "E04"), *variants, [A1_COMPUTE])
    for col, exp in enumerate(("E01", "E04")):
        subset = [r for r in select(rows, exp) if r["variant"] in variants]
        ax, ratio_ax = axes[:, col]
        ax.set_title(f"{exp} · N = {_a1_size(subset[0]['n'])} · reps = {subset[0]['reps']}")
        _a1_series(ax, subset, A1_COMPUTE, iqr=True)
        ratio = [r["ratio"] for r in paired if r["exp_id"] == exp]
        ratio_ax.plot(a1.WORKERS, ratio, "-o", color="#333333", markersize=5)
        ratio_ax.axhline(1, color=REFERENCE_COLOR, linestyle="--")
        for panel in (ax, ratio_ax):
            _a1_worker_axis(panel)
        ax.set_ylabel("Thời gian tính toán (ms)")
        ratio_ax.set_ylabel("False Sharing / Padded (×)")
    low = min(ax.get_ylim()[0] for ax in axes[1])
    high = max(ax.get_ylim()[1] for ax in axes[1])
    for ax in axes[1]:
        ax.set_ylim(low, high)
    _a1_note(fig, "Trên: median và Q1–Q3, mỗi ô có thang ms riêng. Dưới: tỷ số median, trên 1 có lợi cho Padding.",
             axes[0, 0])
    return fig


def _a1_mpi(rows, costs=False):
    runs = select(rows, "E17")
    subset = [r for r in runs if r["variant"] in ("omp_reduction", "mpi")]
    fields = ("peak_rss_max_mib", "t_comm_median_ms") if costs else (A1_COMPUTE, A1_SPEEDUP, A1_EFFICIENCY)
    labels = (("Peak RSS lớn nhất (MiB)", "Thời gian MPI_Reduce (ms)") if costs else
              ("Median thời gian tính toán (ms)", "Speedup so với Sequential (×)", "Efficiency (%)"))
    title = "E17 · Bộ nhớ và thời gian giao tiếp MPI" if costs else "E17 · So sánh OpenMP Reduction và MPI"
    fig, axes = _figure(len(fields), f"{title} · N = {_a1_size(runs[0]['n'])}", rows)
    for ax, metric, label in zip(axes, fields, labels):
        comm = metric == "t_comm_median_ms"
        _a1_series(ax, [r for r in subset if r["variant"] == "mpi"] if comm else subset,
                   metric, iqr=comm, label_workers=True)
        if metric in (A1_COMPUTE, A1_SPEEDUP):
            _a1_reference(ax, a1.WORKERS, float(_only(select(runs, "E17", variant="seq"), "E17 seq")[metric]), "seq")
        ax.set_ylabel(label)
        _a1_worker_axis(ax, "Số tiến trình MPI p" if comm else "p (luồng OpenMP hoặc tiến trình MPI)")
        ax.set_ylim(bottom=0)
    note = ("RSS MPI là tổng Peak RSS các rank mỗi lượt. MPI_Reduce: median và Q1–Q3, gồm thời gian chờ tại rank 0.\n"
            "t_comm_ms đã nằm trong t_compute_ms.") if costs else (
            "Baseline là median Sequential của E17. Speedup và efficiency dùng cùng phạm vi t_compute_ms.")
    _a1_note(fig, note, axes[0])
    return fig


def plot_a1(rows, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for number, make_figure in enumerate((
        lambda: _a1_scaling(rows, A1_SPEEDUP, "Speedup theo số luồng",
                            "Speedup so với Sequential (×)", "Đường đứt biểu diễn mốc đo tại p = 1."),
        lambda: _a1_scaling(rows, A1_EFFICIENCY, "Hiệu suất OpenMP theo số luồng",
                            "Efficiency (%)", "Efficiency = speedup / p × 100%, baseline Sequential tại cùng N."),
        lambda: _a1_scaling(rows, "bandwidth_median_gbps", "Băng thông hiệu dụng theo số luồng",
                            "Băng thông hiệu dụng (GB/s)",
                            "Băng thông hiệu dụng = 2 × N × 8 byte / thời gian tính toán. Đường đứt: mốc p = 1."),
        lambda: _a1_by_size(rows),
        lambda: _a1_padding(rows),
        lambda: _a1_mpi(rows),
        lambda: _a1_mpi(rows, costs=True),
    ), start=1):
        fig = make_figure()
        for suffix in ("pdf", "png"):
            path = out_dir / f"A1_{number:02}.{suffix}"
            with plt.rc_context({"pdf.fonttype": 42, "savefig.facecolor": "white"}):
                fig.savefig(path, dpi=300)
            written.append(path)
        plt.close(fig)
    return written


A1_TEX_ID = (("TN", "exp_id"), ("Biến thể", "variant"), ("N", "n"), ("p", "threads"))
A1_TEX_PAIR = (("TN", "exp_id"), ("N", "n"), ("p", "threads"))


def _tex_cell(value):
    if isinstance(value, float):
        return f"{value:.5g}"
    escapes = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
               "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
               "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}
    return "".join(escapes.get(char, char) for char in str(value)) or "--"


def _longtable(caption, rows, columns):
    header = " & ".join(_tex_cell(label) for label, _ in columns) + r" \\ \hline"
    body = [" & ".join(_tex_cell(r[field]) for _, field in columns) + r" \\" for r in rows]
    return "\n".join([
        r"\begin{longtable}{" + "l" * len(columns) + "}",
        r"\caption{" + _tex_cell(caption) + r"}\\",
        r"\hline", header, r"\endfirsthead",
        r"\hline", header, r"\endhead",
        r"\hline", r"\endlastfoot", *body, r"\end{longtable}",
    ])


def write_a1_tables(rows, out_dir):
    """Write wide CSVs and report-width longtable fragments."""
    mid = (("Tính (ms)", A1_COMPUTE), ("Speedup (×)", A1_SPEEDUP), ("Eff. (%)", A1_EFFICIENCY))
    resources = (("Cost (p·ms)", "cost_median"), ("BW (GB/s)", "bandwidth_median_gbps"),
                 ("RSS (MiB)", "peak_rss_max_mib"))
    phases = (("Khởi tạo", "t_init_median_ms"), ("Tính toán", A1_COMPUTE),
              ("Tổng", "t_total_median_ms"), ("MPI Reduce", "t_comm_median_ms"))
    fs, pad, red = a1.OMP
    paired_stats = tuple(f"t_compute_{stat}_ms" for stat in ("median", "q1", "q3"))
    mpi_fields = (A1_COMPUTE, A1_SPEEDUP, A1_EFFICIENCY,
                  "t_init_median_ms", "t_total_median_ms", "peak_rss_max_mib")
    padding = a1.pairs(rows, ("E01", "E04"), fs, pad, paired_stats)
    mpi = a1.pairs(rows, ("E17",), red, "mpi", mpi_fields)
    mpi_by_p = {int(r["threads"]): r for r in rows if r["variant"] == "mpi"}
    for pair in mpi:
        pair["mpi_t_comm_median_ms"] = mpi_by_p[pair["threads"]]["t_comm_median_ms"]
    dispersion = [
        {**{f: r[f] for f in a1.IDENTITY}, "phase": phase, "num_runs": r["num_runs"],
         **{f"{stat}_ms": r[f"t_{phase}_{stat}_ms"] for stat in a1.STATS}}
        for r in rows for phase in a1.PHASES if r[f"t_{phase}_median_ms"] != ""
    ]
    table_specs = {
        "a1_summary": (rows, [
            ("A1 – Median các pha đo (ms)", A1_TEX_ID + phases),
            ("A1 – Hiệu năng theo median thời gian tính toán", A1_TEX_ID + mid + resources[:1]),
            ("A1 – Băng thông và bộ nhớ", A1_TEX_ID + resources[1:]),
        ]),
        "a1_fastest": (a1.fastest(rows), [
            ("E01–E03 – Cấu hình nhanh nhất theo N và biến thể", A1_TEX_ID + mid),
        ]),
        "a1_false_sharing_padding": (padding, [
            ("E01 và E04 – False Sharing và Padding (median, Q1, Q3; ms)", A1_TEX_PAIR +
             tuple((f"{label} {stat}", f"{variant}_t_compute_{stat}_ms")
                   for variant, label in ((fs, "FS"), (pad, "Pad")) for stat in ("median", "q1", "q3")) +
             (("FS/Pad (×)", "ratio"),)),
        ]),
        "a1_mpi_openmp": (mpi, [
            ("E17 – Hiệu năng OpenMP Reduction và MPI tại cùng p", A1_TEX_PAIR +
             tuple((f"{label} {metric_label}", f"{variant}_{metric}")
                   for variant, label in ((red, "OMP"), ("mpi", "MPI")) for metric_label, metric in mid)),
            ("E17 – Tổng thời gian, giao tiếp và bộ nhớ", A1_TEX_PAIR + (
                ("OMP tổng (ms)", f"{red}_t_total_median_ms"), ("MPI tổng (ms)", "mpi_t_total_median_ms"),
                ("Reduce (ms)", "mpi_t_comm_median_ms"), ("OMP RSS (MiB)", f"{red}_peak_rss_max_mib"),
                ("MPI RSS (MiB)", "mpi_peak_rss_max_mib"), ("OMP/MPI (×)", "ratio"),
            )),
        ]),
        "a1_dispersion": (dispersion, [
            ("A1 – Độ phân tán các pha đo (ms, độ lệch chuẩn mẫu)", A1_TEX_ID + (("Pha", "phase"),) +
             tuple((label, f"{stat}_ms") for label, stat in
                   (("Median", "median"), ("Min", "min"), ("Q1", "q1"), ("Q3", "q3"),
                    ("Max", "max"), ("IQR", "iqr"), ("SD", "std")))),
        ]),
    }
    written = []
    for name, (table, sections) in table_specs.items():
        csv_path = out_dir / f"{name}.csv"
        tex_path = out_dir / f"{name}.tex"
        rb.write_csv_rows(csv_path, list(table[0]), table)
        tex_path.write_text(
            "% UTF-8; requires longtable. Include with \\input in the report.\n"
            "\\begingroup\\small\\setlength{\\tabcolsep}{3pt}\n"
            + "\n\n".join(_longtable(title, table, cols) for title, cols in sections)
            + "\n\\endgroup\n", encoding="utf-8",
        )
        written.extend((csv_path, tex_path))
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot the official A1 or A2 (E05-E16, E18) results from CSV files.")
    parser.add_argument("--a1-dir", type=Path, help="Official A1 directory containing raw, summary and quality.json")
    parser.add_argument("--a1-output", type=Path, help="A1 output root (required with --a1-dir)")
    parser.add_argument("--summary", type=Path, default=ROOT / "results/a2/summary/a2_summary.csv")
    parser.add_argument("--raw", type=Path, default=ROOT / "results/a2/raw/a2_kmeans_runs.csv")
    parser.add_argument("--sse-dir", type=Path, default=ROOT / "results/a2/raw/sse")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/a2/figures")
    parser.add_argument("--tables", type=Path, default=ROOT / "results/a2/summary/a2_tables.md")
    args = parser.parse_args(argv)

    if args.a1_dir is not None:
        if args.a1_output is None:
            parser.error("--a1-output is required with --a1-dir")
        output = args.a1_output
        metadata, quality = a1.read_metadata(args.a1_dir)
        raw = load_rows(args.a1_dir / "raw/a1_dot_runs.csv")
        rows = a1.summarize(raw, metadata, quality)
        a1.check_reference(rows, load_rows(args.a1_dir / "summary/a1_summary.csv"))
        for path in plot_a1(rows, output / "figures") + write_a1_tables(rows, output / "tables"):
            print(f"wrote {path}")
        print(f"Validated {len(rows)} configurations, {quality['measured']} measurements, {quality['warmups']} warmups.")
        return 0
    if args.a1_output is not None:
        parser.error("--a1-output requires --a1-dir")

    summary = load_rows(args.summary)
    raw = load_rows(args.raw)
    check_summary_matches_raw(summary, raw)
    written = [
        plot(summary, args.out_dir)
        for plot in (plot_scaling, plot_contention, plot_schedule, plot_sweep_n, plot_sweep_d,
                     plot_sweep_k, plot_sweep_d_synth, plot_rss, plot_init,
                     plot_e18_scaling, plot_e18_overhead)
    ]
    written.append(plot_sse(args.sse_dir, args.out_dir, summary[0]["machine_id"]))
    written.append(plot_convergence(raw, args.out_dir))
    write_tables(summary, raw, args.tables)
    for path in written + [args.tables]:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
