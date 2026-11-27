"""Summarise the raw measurements and draw the figures used in the report.

Inputs : results/raw/measurements.csv, runs.csv, ranks.csv
Outputs: results/summary/summary.csv   per configuration: median, quartiles and IQR of the
                                       end-to-end time, medians of the phase times, compute
                                       imbalance, memory, transferred bytes
         results/summary/speedup.csv   strong scaling: S = T(blocked_seq) / T, E = S / P
                                       (medians) for MPI ranks and OpenMP threads
         results/summary/weak.csv      weak scaling efficiencies
         results/summary/limits.csv    largest completed size per configuration
         results/summary/tables.tex    LaTeX tables included by the report
         results/figures/*.png         figures

All times are medians over the measured repetitions; the MPI time is the end-to-end time
seen by rank 0 (scatter + bcast + compute + gather, separated by barriers).

    python scripts/analyze.py [--results results]
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SIZE_COLORS = ["#9ec5f4", "#6aa5ec", "#2a78d6", "#15467f", "#0c2d52"]
PHASE_COLORS = {"scatter": "#9ec5f4", "bcast": "#eb6834", "compute": "#2a78d6",
                "gather": "#4a3aa7"}
C_MPI, C_OMP, C_SEQ = "#2a78d6", "#eb6834", "#52514e"
PHYS, LOGICAL = 8, 16
PHASES = ["scatter", "bcast", "compute", "gather"]


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_title(title, color=INK, loc="left", fontsize=10.5)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)


def count_axis(ax, counts):
    ax.set_xscale("log", base=2)
    ax.set_xticks(counts)
    ax.set_xticklabels([str(p) for p in counts])
    ax.minorticks_off()
    ax.axvspan(PHYS, LOGICAL * 1.04, color="#f3f2ee", zorder=0)


def fmt_t(x):
    if x >= 1:
        return f"{x:.2f} s"
    if x >= 1e-3:
        return f"{x * 1e3:.1f} ms"
    return f"{x * 1e6:.0f} $\\mu$s"


def stats(values):
    t = np.array(values, dtype=float)
    q1, med, q3 = np.percentile(t, [25, 50, 75])
    return {"reps": len(t), "median_s": med, "q1_s": q1, "q3_s": q3,
            "rel_iqr_pct": 100 * (q3 - q1) / med if med > 0 else 0.0}


def tt(s):
    return f"\\texttt{{{s.replace('_', chr(92) + '_')}}}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    res = args.results
    sum_dir, fig_dir = os.path.join(res, "summary"), os.path.join(res, "figures")
    os.makedirs(sum_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 150, "savefig.bbox": "tight"})

    meas = list(csv.DictReader(open(os.path.join(res, "raw", "measurements.csv"))))
    runs = list(csv.DictReader(open(os.path.join(res, "raw", "runs.csv"))))
    rpath = os.path.join(res, "raw", "ranks.csv")
    ranks = list(csv.DictReader(open(rpath))) if os.path.exists(rpath) else []
    keyf = ("experiment", "method", "n", "ranks", "threads", "hosts", "barriers")

    def key_of(r):
        return (r["experiment"], r["method"], int(r["n"]), int(r["ranks"]), int(r["threads"]),
                r["hosts"], int(r["barriers"]))

    run_by = {key_of(r): r for r in runs}

    # ---------- per-configuration summary ----------
    groups = {}
    for r in meas:
        if r["phase"] == "measure":
            groups.setdefault(key_of(r), []).append(r)
    S = {}
    for key, rows in groups.items():
        run = run_by[key]
        if run["status"] != "ok":
            continue
        s = stats([float(r["time_per_mult_s"]) for r in rows])
        s.update(dict(zip(keyf, key)))
        s["program"] = run["program"]
        for ph in PHASES + ["compute_min", "compute_max"]:
            vals = [float(r[f"{ph}_s"]) for r in rows if r[f"{ph}_s"]]
            s[f"{ph}_median_s"] = float(np.median(vals)) if vals else ""
        allrows = [r for r in meas if key_of(r) == key]  # warm-up + measured
        s["launch_overhead_s"] = float(run["wall_time_s"]) - sum(
            float(r["time_per_mult_s"]) * int(r["inner"]) for r in allrows)
        imb = [float(r["compute_max_s"]) / float(r["compute_min_s"]) for r in rows
               if r["compute_min_s"] and float(r["compute_min_s"]) > 0]
        s["imbalance_max_over_min"] = float(np.median(imb)) if imb else ""
        s.update({"inner": rows[0]["inner"], "dtype": "float64",
                  "representation": "dense row-major",
                  "warmup_runs": run["warmup_runs"], "nodes": int(run["nodes"] or 1),
                  "peak_ws_max_rank_mb": int(run["peak_working_set_bytes"]) / 1e6,
                  "peak_ws_sum_ranks_mb": int(run["sum_rank_peak_ws_bytes"]) / 1e6,
                  "peak_private_max_rank_mb": int(run["peak_private_bytes"]) / 1e6,
                  "mpi_init_max_s": run["mpi_init_max_s"],
                  "oversubscribed": run["oversubscribed"]})
        for b in ("scatter", "bcast", "gather"):
            for loc in ("local", "remote"):
                v = run[f"bytes_{b}_{loc}"]
                s[f"bytes_{b}_{loc}"] = float(v) if v else 0.0
        S[key] = s
    fields = [*keyf, "program", "representation", "dtype", "reps", "warmup_runs", "inner",
              "median_s", "q1_s", "q3_s", "rel_iqr_pct", *[f"{p}_median_s" for p in PHASES],
              "compute_min_median_s", "compute_max_median_s", "imbalance_max_over_min",
              "nodes", "peak_ws_max_rank_mb", "peak_ws_sum_ranks_mb", "peak_private_max_rank_mb",
              "mpi_init_max_s", "launch_overhead_s", "bytes_scatter_local", "bytes_scatter_remote",
              "bytes_bcast_local", "bytes_bcast_remote", "bytes_gather_local",
              "bytes_gather_remote", "oversubscribed"]
    with open(os.path.join(sum_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in sorted(S.values(), key=lambda s: tuple(s[k] for k in keyf)):
            w.writerow({k: (f"{s[k]:.6g}" if isinstance(s[k], float) else s[k]) for k in fields})

    def get(exp, m, n, P=1, t=1, hosts="local", barriers=1):
        return S.get((exp, m, n, P, t, hosts, barriers))

    # ---------- limits ----------
    with open(os.path.join(sum_dir, "limits.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "method", "ranks", "threads", "hosts", "barriers",
                    "largest_ok_n", "largest_attempted_n", "failures"])
        cfgs = sorted({(r["experiment"], r["method"], int(r["ranks"]), int(r["threads"]),
                        r["hosts"], int(r["barriers"])) for r in runs})
        for k in cfgs:
            mine = [r for r in runs if (r["experiment"], r["method"], int(r["ranks"]),
                                        int(r["threads"]), r["hosts"], int(r["barriers"])) == k]
            ok = [int(r["n"]) for r in mine if r["status"] == "ok"]
            att = [int(r["n"]) for r in mine if r["status"] != "skipped"]
            fail = "; ".join(f"n={r['n']}: {r['status']} ({r['note']})" for r in mine
                             if r["status"] != "ok")
            w.writerow([*k, max(ok) if ok else "", max(att) if att else "", fail or "none"])

    tex = ["% Generated by scripts/analyze.py -- do not edit by hand."]

    # =====================================================================
    # Strong scaling (one node): MPI ranks vs OpenMP threads vs sequential
    # =====================================================================
    st = [s for s in S.values() if s["experiment"] == "strong"]
    sizes = sorted({s["n"] for s in st})
    rank_counts = sorted({s["ranks"] for s in st})
    omp_threads = sorted({s["threads"] for s in S.values()
                          if s["experiment"] == "baselines" and s["method"] == "blocked_omp"})
    sp_rows = []
    for n in sizes:
        base = get("baselines", "blocked_seq", n)
        if not base:
            continue
        mpi1 = get("strong", "mpi_blocked", n, 1)
        for P in rank_counts:
            t = get("strong", "mpi_blocked", n, P)
            if t:
                sp = base["median_s"] / t["median_s"]
                sp_rows.append({"impl": "mpi", "n": n, "count": P,
                                "tseq_median_s": base["median_s"], "t_median_s": t["median_s"],
                                "t_rel_iqr_pct": t["rel_iqr_pct"], "speedup": sp,
                                "efficiency": sp / P,
                                "speedup_low": base["q1_s"] / t["q3_s"],
                                "speedup_high": base["q3_s"] / t["q1_s"],
                                "speedup_vs_own_1": (mpi1["median_s"] / t["median_s"]) if mpi1 else "",
                                "compute_speedup": base["median_s"] / t["compute_median_s"],
                                "comm_fraction": 1 - t["compute_median_s"] / t["median_s"],
                                "gflops": 2 * n ** 3 / t["median_s"] / 1e9})
        omp1 = get("baselines", "blocked_omp", n, 1, 1)
        for p in omp_threads:
            t = get("baselines", "blocked_omp", n, 1, p)
            if t:
                sp = base["median_s"] / t["median_s"]
                sp_rows.append({"impl": "omp", "n": n, "count": p,
                                "tseq_median_s": base["median_s"], "t_median_s": t["median_s"],
                                "t_rel_iqr_pct": t["rel_iqr_pct"], "speedup": sp,
                                "efficiency": sp / p,
                                "speedup_low": base["q1_s"] / t["q3_s"],
                                "speedup_high": base["q3_s"] / t["q1_s"],
                                "speedup_vs_own_1": (omp1["median_s"] / t["median_s"]) if omp1 else "",
                                "compute_speedup": "", "comm_fraction": "",
                                "gflops": 2 * n ** 3 / t["median_s"] / 1e9})
    if sp_rows:
        with open(os.path.join(sum_dir, "speedup.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sp_rows[0].keys()))
            w.writeheader()
            for r in sp_rows:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

    def sprow(impl, n, c):
        for r in sp_rows:
            if r["impl"] == impl and r["n"] == n and r["count"] == c:
                return r
        return None

    size_color = {n: SIZE_COLORS[(i + max(0, len(SIZE_COLORS) - len(sizes))) % len(SIZE_COLORS)]
                  for i, n in enumerate(sizes)}

    if sp_rows:
        # Figure: speed-up over blocked_seq, MPI ranks (left) and OpenMP threads (right)
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
        for ax, impl, counts, ttl in ((axes[0], "mpi", rank_counts, "MPI ranks P (1 thread each)"),
                                      (axes[1], "omp", omp_threads, "OpenMP threads p (Assignment 3)")):
            for n in sizes:
                rows = [sprow(impl, n, c) for c in counts if sprow(impl, n, c)]
                if not rows:
                    continue
                x = [r["count"] for r in rows]
                ax.fill_between(x, [r["speedup_low"] for r in rows],
                                [r["speedup_high"] for r in rows], color=size_color[n],
                                alpha=0.15, linewidth=0)
                ax.plot(x, [r["speedup"] for r in rows], marker="o", markersize=4,
                        linewidth=1.8, color=size_color[n], label=f"n = {n}")
            ax.plot([1, LOGICAL], [1, LOGICAL], linestyle="--", color=INK2, linewidth=1,
                    label="ideal")
            ax.set_yscale("log", base=2)
            ax.set_yticks([0.5, 1, 2, 4, 8, 16])
            ax.set_yticklabels(["0.5", "1", "2", "4", "8", "16"])
            count_axis(ax, counts)
            style(ax, ttl, "speed-up over blocked_seq" if impl == "mpi" else "",
                  "Distributed (MPI), one node" if impl == "mpi" else "Shared memory (OpenMP)")
        axes[1].legend(frameon=False, fontsize=8, loc="upper left")
        fig.text(0.5, -0.04, "Speed-up = median T(blocked_seq) / median T (end-to-end for MPI); "
                 "band: quartile range; grey band: SMT (9-16 contexts on 8 physical cores)",
                 ha="center", color=INK2, fontsize=8.5)
        fig.savefig(os.path.join(fig_dir, "fig_strong_speedup.png"))
        plt.close(fig)

        # Figure: phase breakdown (absolute, seconds) for two sizes
        show = sorted(set([n for n in sizes if n >= 2048][:1] + sizes[-1:]))
        markers = {"scatter": "v", "bcast": "o", "compute": "s", "gather": "^"}
        fig, axes = plt.subplots(1, len(show), figsize=(5.1 * len(show), 3.7))
        axes = np.atleast_1d(axes)
        for ax, n in zip(axes, show):
            Ps = [P for P in rank_counts if get("strong", "mpi_blocked", n, P)]
            for ph in PHASES:
                # With P = 1 scatter and bcast move no data (only the call overhead).
                pp = [P for P in Ps if ph in ("compute", "gather") or P > 1]
                ax.plot(pp, [get("strong", "mpi_blocked", n, P)[f"{ph}_median_s"] for P in pp],
                        marker=markers[ph], markersize=4.5, linewidth=1.8,
                        color=PHASE_COLORS[ph], label=ph)
            ax.plot(Ps, [get("strong", "mpi_blocked", n, P)["median_s"] for P in Ps],
                    color=INK, linestyle="--", linewidth=1.2, label="end-to-end")
            base = get("baselines", "blocked_seq", n)
            if base:
                ax.scatter([1], [base["median_s"]], marker="D", s=28, color="white",
                           edgecolor=INK, zorder=5, label="blocked_seq")
            o = [(p, get("baselines", "blocked_omp", n, 1, p)) for p in omp_threads]
            o = [(p, s) for p, s in o if s]
            if o:
                ax.plot([p for p, _ in o], [s["median_s"] for _, s in o], color=C_OMP,
                        linestyle=":", linewidth=1.4, label="OpenMP, p threads")
            ax.set_yscale("log")
            count_axis(ax, Ps)
            style(ax, "MPI ranks P (OpenMP: threads p)",
                  "median time (s)" if n == show[0] else "", f"Where the time goes, n = {n}")
        axes[-1].legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.text(0.5, -0.04, "Medians of the four barrier-separated phases (they add up to the "
                 "end-to-end time); exact values in the phase table",
                 ha="center", color=INK2, fontsize=8.5)
        fig.savefig(os.path.join(fig_dir, "fig_phases.png"))
        plt.close(fig)

    # ---------- tables: strong scaling ----------
    if sp_rows:
        tex.append("\\newcommand{\\StrongTimeTable}{")
        tex.append("\\begin{tabular}{r r r " + "r " * len(rank_counts) + "}\\toprule")
        tex.append(f"& basic & blocked & \\multicolumn{{{len(rank_counts)}}}{{c}}"
                   f"{{MPI end-to-end, $P$ ranks}} \\\\\\cmidrule(lr){{4-{3 + len(rank_counts)}}}")
        tex.append("$n$ & \\texttt{ijk} & \\texttt{seq} & "
                   + " & ".join(f"{P}" for P in rank_counts) + " \\\\\\midrule")
        for n in sizes:
            b = get("baselines", "blocked_seq", n)
            bi = get("baselines", "basic_ijk", n)
            cells = [f"{fmt_t(bi['median_s'])}" if bi else "--",
                     f"{fmt_t(b['median_s'])} {{\\scriptsize({b['rel_iqr_pct']:.0f})}}" if b else "--"]
            for P in rank_counts:
                t = get("strong", "mpi_blocked", n, P)
                cells.append(f"{fmt_t(t['median_s'])} {{\\scriptsize({t['rel_iqr_pct']:.0f})}}"
                             if t else "--")
            tex.append(f"{n} & " + " & ".join(cells) + " \\\\")
        tex.append("\\bottomrule\\end{tabular}}")

        tex.append("\\newcommand{\\StrongSpeedupTable}{")
        cols = sorted(set(rank_counts) | set(omp_threads))
        tex.append("\\begin{tabular}{r l " + "r " * len(cols) + "}\\toprule")
        tex.append("$n$ & & " + " & ".join(f"{c}" for c in cols) + " \\\\\\midrule")
        for n in sizes:
            for impl, lab in (("mpi", "MPI, $P$ ranks"), ("omp", "OpenMP, $p$ thr.")):
                cells = []
                for c in cols:
                    r = sprow(impl, n, c)
                    cells.append(f"{r['speedup']:.2f} {{\\scriptsize\\color{{codecomment}}"
                                 f"{100 * r['efficiency']:.0f}\\%}}" if r else "")
                tex.append(f"{n if impl == 'mpi' else ''} & {lab} & " + " & ".join(cells) + " \\\\")
            tex.append("\\addlinespace[2pt]")
        tex.append("\\bottomrule\\end{tabular}}")

        tex.append("\\newcommand{\\PhaseTable}{")
        tex.append("\\begin{tabular}{r r r r r r r r r}\\toprule")
        tex.append("$n$ & $P$ & scatter & bcast & compute & gather & end-to-end & "
                   "non-compute & max/min compute \\\\\\midrule")
        for n in sizes:
            for P in rank_counts:
                t = get("strong", "mpi_blocked", n, P)
                if not t:
                    continue
                nc = 1 - t["compute_median_s"] / t["median_s"]
                tex.append(f"{n if P == rank_counts[0] else ''} & {P} & "
                           + " & ".join(fmt_t(t[f"{ph}_median_s"]) for ph in PHASES)
                           + f" & {fmt_t(t['median_s'])} & {100 * nc:.1f}\\,\\% & "
                           + (f"{t['imbalance_max_over_min']:.2f}" if t["imbalance_max_over_min"] != "" else "--")
                           + " \\\\")
            tex.append("\\addlinespace[2pt]")
        tex.append("\\bottomrule\\end{tabular}}")

        # P = 1 overhead: MPI with one rank vs blocked_seq and blocked_omp(1)
        tex.append("\\newcommand{\\OverheadTable}{")
        tex.append("\\begin{tabular}{r r r r r r r}\\toprule")
        tex.append("$n$ & \\texttt{blocked\\_seq} & OpenMP $p=1$ & MPI $P=1$ & MPI compute & "
                   "MPI gather (copy) & MPI / seq \\\\\\midrule")
        for n in sizes:
            b, o, m = (get("baselines", "blocked_seq", n), get("baselines", "blocked_omp", n, 1, 1),
                       get("strong", "mpi_blocked", n, 1))
            if not (b and m):
                continue
            tex.append(f"{n} & {fmt_t(b['median_s'])} & {fmt_t(o['median_s']) if o else '--'} & "
                       f"{fmt_t(m['median_s'])} & {fmt_t(m['compute_median_s'])} & "
                       f"{fmt_t(m['gather_median_s'])} & {m['median_s'] / b['median_s']:.3f} \\\\")
        tex.append("\\bottomrule\\end{tabular}}")

        # Follow-up: P = 1 measured again in new launches (experiment repeat_p1)
        rp = [s for s in S.values() if s["experiment"] == "repeat_p1"]
        if rp:
            tex.append("\\newcommand{\\RepeatOneTable}{")
            tex.append("\\begin{tabular}{r l r r}\\toprule $n$ & program & main campaign & "
                       "follow-up \\\\\\midrule")
            for n in sorted({s["n"] for s in rp}):
                for m, exp_main, P, t in (("blocked_seq", "baselines", 1, 1),
                                          ("blocked_omp", "baselines", 1, 1),
                                          ("mpi_blocked", "strong", 1, 1)):
                    a, b = get(exp_main, m, n, P, t), get("repeat_p1", m, n, P, t)
                    if not (a and b):
                        continue
                    lab = {"blocked_seq": "\\texttt{blocked\\_seq}",
                           "blocked_omp": "OpenMP, $p=1$", "mpi_blocked": "MPI, $P=1$"}[m]
                    tex.append(f"{n if m == 'blocked_seq' else ''} & {lab} & "
                               f"{fmt_t(a['median_s'])} {{\\scriptsize({a['rel_iqr_pct']:.0f})}} & "
                               f"{fmt_t(b['median_s'])} {{\\scriptsize({b['rel_iqr_pct']:.0f})}} \\\\")
                tex.append("\\addlinespace[2pt]")
            tex.append("\\bottomrule\\end{tabular}}")

        # Launch: MPI_Init and wall time of the launch outside the timed multiplications
        n0 = sizes[0]
        tex.append("\\newcommand{\\LaunchTable}{")
        tex.append("\\begin{tabular}{l " + "r " * len(rank_counts) + "}\\toprule")
        tex.append(f"$n={n0}$ & " + " & ".join(f"$P={P}$" for P in rank_counts)
                   + " \\\\\\midrule")
        ms = [get("strong", "mpi_blocked", n0, P) for P in rank_counts]
        tex.append("\\texttt{MPI\\_Init}, slowest rank & " + " & ".join(
            fmt_t(float(m["mpi_init_max_s"])) if m else "--" for m in ms) + " \\\\")
        tex.append("launch overhead & " + " & ".join(
            fmt_t(m["launch_overhead_s"]) if m else "--" for m in ms) + " \\\\")
        tex.append("\\bottomrule\\end{tabular}}")
        b = get("baselines", "blocked_seq", n0)
        if b:
            tex.append(f"\\newcommand{{\\LaunchSeq}}{{{fmt_t(b['launch_overhead_s'])}}}")

        # Transfer: logical payload and effective rate of each phase
        tex.append("\\newcommand{\\TransferTable}{")
        tex.append("\\begin{tabular}{r r r r r r r r}\\toprule")
        tex.append("& & \\multicolumn{3}{c}{Payload to other ranks (MB)} & "
                   "\\multicolumn{3}{c}{Effective rate (GB/s)} \\\\"
                   "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}")
        tex.append("$n$ & $P$ & scatter & bcast & gather & scatter & bcast & gather \\\\\\midrule")
        for n in sizes:
            for P in rank_counts:
                t = get("strong", "mpi_blocked", n, P)
                if not t or P == 1:
                    continue
                by = {b: t[f"bytes_{b}_local"] + t[f"bytes_{b}_remote"]
                      for b in ("scatter", "bcast", "gather")}
                tex.append(f"{n if P == rank_counts[1] else ''} & {P} & "
                           + " & ".join(f"{by[b] / 1e6:.0f}" for b in ("scatter", "bcast", "gather"))
                           + " & " + " & ".join(f"{by[b] / t[f'{b}_median_s'] / 1e9:.1f}"
                                                for b in ("scatter", "bcast", "gather")) + " \\\\")
            tex.append("\\addlinespace[2pt]")
        tex.append("\\bottomrule\\end{tabular}}")

        # Memory: max rank, sum of ranks and the storage model
        tex.append("\\newcommand{\\MemoryTable}{")
        mem_P = [P for P in rank_counts if P in (1, 2, 4, 8, 16)]
        tex.append("\\begin{tabular}{r l " + "r " * len(mem_P) + "}\\toprule")
        tex.append("$n$ & & " + " & ".join(f"$P={P}$" for P in mem_P) + " \\\\\\midrule")
        for n in [n for n in sizes if n >= 2048]:
            rows = {"rank 0 (MB)": [], "other rank, max (MB)": [], "sum of ranks (MB)": [],
                    "model, sum (MB)": []}
            for P in mem_P:
                t = get("strong", "mpi_blocked", n, P)
                rr = [r for r in ranks if r["experiment"] == "strong" and int(r["n"]) == n
                      and int(r["ranks"]) == P and int(r["threads"]) == 1]
                r0 = [float(r["peak_working_set_bytes"]) for r in rr if r["rank"] == "0"]
                ro = [float(r["peak_working_set_bytes"]) for r in rr if r["rank"] != "0"]
                model = 8 * n * n * ((3 + 1 / P) + (P - 1) * (1 + 2 / P)) / 1e6
                rows["rank 0 (MB)"].append(f"{r0[0] / 1e6:.0f}" if r0 else "--")
                rows["other rank, max (MB)"].append(f"{max(ro) / 1e6:.0f}" if ro else "--")
                rows["sum of ranks (MB)"].append(f"{t['peak_ws_sum_ranks_mb']:.0f}" if t else "--")
                rows["model, sum (MB)"].append(f"{model:.0f}")
            for i, (lab, vals) in enumerate(rows.items()):
                tex.append(f"{n if i == 0 else ''} & {lab} & " + " & ".join(vals) + " \\\\")
            b = get("baselines", "blocked_seq", n)
            o = get("baselines", "blocked_omp", n, 1, 16)
            tex.append(f" & \\textit{{blocked\\_seq / OpenMP p=16 (MB)}} & "
                       f"\\multicolumn{{{len(mem_P)}}}{{l}}{{"
                       f"{b['peak_ws_max_rank_mb']:.0f} / {o['peak_ws_max_rank_mb']:.0f}}} \\\\"
                       if b and o else " & & \\\\")
            tex.append("\\addlinespace[2pt]")
        tex.append("\\bottomrule\\end{tabular}}")

        # Figure: memory of the node vs P
        fig, ax = plt.subplots(figsize=(5.4, 3.5))
        for n in [n for n in sizes if n >= 2048]:
            Ps = [P for P in rank_counts if get("strong", "mpi_blocked", n, P)]
            ax.plot(Ps, [get("strong", "mpi_blocked", n, P)["peak_ws_sum_ranks_mb"] / 1e3 for P in Ps],
                    marker="o", markersize=4, linewidth=1.8, color=size_color[n], label=f"n = {n}")
            ax.plot(Ps, [8 * n * n * ((3 + 1 / P) + (P - 1) * (1 + 2 / P)) / 1e9 for P in Ps],
                    linestyle=":", color=size_color[n], linewidth=1.2)
            b = get("baselines", "blocked_seq", n)
            if b:
                ax.scatter([1], [b["peak_ws_max_rank_mb"] / 1e3], marker="s", color=size_color[n],
                           edgecolor=INK2, zorder=5, s=22)
        count_axis(ax, rank_counts)
        ax.set_yscale("log")
        style(ax, "MPI ranks P", "sum of rank peak working sets (GB)",
              "Memory of the node")
        ax.plot([], [], linestyle=":", color=INK2, label="storage model")
        ax.scatter([], [], marker="s", color="white", edgecolor=INK2, label="blocked_seq")
        ax.legend(frameon=False, fontsize=7.5)
        fig.savefig(os.path.join(fig_dir, "fig_memory.png"))
        plt.close(fig)

    # =====================================================================
    # Hybrid ranks x threads
    # =====================================================================
    hy = [s for s in S.values() if s["experiment"] == "hybrid"]
    if hy:
        hn = sorted({s["n"] for s in hy})[0]
        combos = {}
        for s in hy:
            combos.setdefault(s["ranks"] * s["threads"], []).append(s)
        for tot in (8, 16):  # add the pure-MPI and pure-OpenMP ends
            m = get("strong", "mpi_blocked", hn, tot)
            if m:
                combos.setdefault(tot, []).append(m)
        base = get("baselines", "blocked_seq", hn)
        tex.append("\\newcommand{\\HybridTable}{")
        tex.append("\\begin{tabular}{r r r r r r r r}\\toprule")
        tex.append("$P \\times t$ & $P$ & $t$ & end-to-end & compute & non-compute & speed-up & "
                   "sum of WS (MB) \\\\\\midrule")
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5), sharey=True)
        for ax, tot in zip(axes, (8, 16)):
            lst = sorted(combos.get(tot, []), key=lambda s: s["ranks"])
            labels = [f"{s['ranks']}×{s['threads']}" for s in lst]
            x = np.arange(len(lst))
            comp = np.array([s["compute_median_s"] for s in lst])
            tot_t = np.array([s["median_s"] for s in lst])
            ax.bar(x, comp, width=0.7, color=PHASE_COLORS["compute"], label="compute",
                   edgecolor="white", linewidth=1)
            ax.bar(x, tot_t - comp, bottom=comp, width=0.7, color=PHASE_COLORS["bcast"],
                   label="scatter + bcast + gather", edgecolor="white", linewidth=1)
            o = get("baselines", "blocked_omp", hn, 1, tot)
            if o:
                ax.axhline(o["median_s"], color=C_OMP, linestyle=":", linewidth=1.3)
                ax.text(-0.45, o["median_s"] * 1.01, f"OpenMP only, p = {tot}", ha="left",
                        va="bottom", color=INK2, fontsize=8,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1))
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            style(ax, "ranks P × threads per rank t", "median time (s)" if tot == 8 else "",
                  f"{tot} execution contexts, n = {hn}")
            for s in lst:
                tex.append(f"{tot} & {s['ranks']} & {s['threads']} & {fmt_t(s['median_s'])} "
                           f"{{\\scriptsize({s['rel_iqr_pct']:.0f})}} & {fmt_t(s['compute_median_s'])} & "
                           f"{100 * (1 - s['compute_median_s'] / s['median_s']):.1f}\\,\\% & "
                           + (f"{base['median_s'] / s['median_s']:.2f}" if base else "--")
                           + f" & {s['peak_ws_sum_ranks_mb']:.0f} \\\\")
            if o:
                tex.append(f"{tot} & -- & {tot} & {fmt_t(o['median_s'])} "
                           f"{{\\scriptsize({o['rel_iqr_pct']:.0f})}} & & & "
                           + (f"{base['median_s'] / o['median_s']:.2f}" if base else "--")
                           + f" & {o['peak_ws_max_rank_mb']:.0f} \\\\")
            tex.append("\\addlinespace[2pt]")
        axes[0].legend(frameon=False, fontsize=8, loc="lower right")
        fig.savefig(os.path.join(fig_dir, "fig_hybrid.png"))
        plt.close(fig)
        tex.append("\\bottomrule\\end{tabular}}")

    # =====================================================================
    # Weak scaling
    # =====================================================================
    wk = sorted([s for s in S.values() if s["experiment"] == "weak"], key=lambda s: s["ranks"])
    if wk:
        w1 = [s for s in wk if s["ranks"] == 1][0]
        n0 = w1["n"]
        wrows = []
        for s in wk:
            P, n = s["ranks"], s["n"]
            work_ratio = (n ** 3 / P) / n0 ** 3  # flops per rank relative to P = 1
            wrows.append({"ranks": P, "n": n, "flops_per_rank_rel": work_ratio,
                          "median_s": s["median_s"], "rel_iqr_pct": s["rel_iqr_pct"],
                          "compute_median_s": s["compute_median_s"],
                          "efficiency_end_to_end": w1["median_s"] * work_ratio / s["median_s"],
                          "efficiency_compute": w1["compute_median_s"] * work_ratio / s["compute_median_s"],
                          "non_compute_fraction": 1 - s["compute_median_s"] / s["median_s"],
                          "gflops": 2 * n ** 3 / s["median_s"] / 1e9})
        with open(os.path.join(sum_dir, "weak.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(wrows[0].keys()))
            w.writeheader()
            for r in wrows:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
        tex.append("\\newcommand{\\WeakTable}{")
        tex.append("\\begin{tabular}{r r r r r r r r}\\toprule")
        tex.append("$P$ & $n$ & flops/rank & end-to-end & compute & non-compute & "
                   "$E_w$ end-to-end & $E_w$ compute \\\\\\midrule")
        for r in wrows:
            tex.append(f"{r['ranks']} & {r['n']} & {r['flops_per_rank_rel']:.3f} & "
                       f"{fmt_t(r['median_s'])} {{\\scriptsize({r['rel_iqr_pct']:.0f})}} & "
                       f"{fmt_t(r['compute_median_s'])} & {100 * r['non_compute_fraction']:.1f}\\,\\% & "
                       f"{r['efficiency_end_to_end']:.2f} & {r['efficiency_compute']:.2f} \\\\")
        tex.append("\\bottomrule\\end{tabular}}")
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        Ps = [r["ranks"] for r in wrows]
        ax.plot(Ps, [r["efficiency_end_to_end"] for r in wrows], marker="o", markersize=4,
                color=C_MPI, linewidth=1.8, label="end-to-end")
        ax.plot(Ps, [r["efficiency_compute"] for r in wrows], marker="s", markersize=4,
                color=PHASE_COLORS["gather"], linewidth=1.8, linestyle="--",
                label="compute phase only")
        ax.axhline(1, color=INK2, linewidth=1, linestyle=":")
        for r in wrows:
            ax.annotate(f"n={r['n']}", (r["ranks"], r["efficiency_end_to_end"]),
                        textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7,
                        color=INK2)
        count_axis(ax, Ps)
        ax.set_ylim(0, 1.15)
        style(ax, "MPI ranks P", "weak-scaling efficiency",
              f"Weak scaling, 2·{n0}³ flops per rank")
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        fig.savefig(os.path.join(fig_dir, "fig_weak.png"))
        plt.close(fig)

    # =====================================================================
    # Barrier supplementary
    # =====================================================================
    br = [s for s in S.values() if s["experiment"] == "barriers"]
    if br:
        tex.append("\\newcommand{\\BarrierTable}{")
        tex.append("\\begin{tabular}{r r r r r}\\toprule $n$ & $P$ & with phase barriers & "
                   "without & ratio \\\\\\midrule")
        for s in sorted(br, key=lambda s: (s["n"], s["ranks"])):
            wb = get("strong", "mpi_blocked", s["n"], s["ranks"])
            if not wb:
                continue
            tex.append(f"{s['n']} & {s['ranks']} & {fmt_t(wb['median_s'])} "
                       f"{{\\scriptsize({wb['rel_iqr_pct']:.0f})}} & {fmt_t(s['median_s'])} "
                       f"{{\\scriptsize({s['rel_iqr_pct']:.0f})}} & "
                       f"{s['median_s'] / wb['median_s']:.3f} \\\\")
        tex.append("\\bottomrule\\end{tabular}}")

    # =====================================================================
    # Two-node experiment
    # =====================================================================
    mn = [s for s in S.values() if s["experiment"] == "multinode"]
    if mn:
        mn_sizes = sorted({s["n"] for s in mn})
        tex.append("\\newcommand{\\MultinodeTable}{")
        tex.append("\\begin{tabular}{r l r r r r r r r r}\\toprule")
        tex.append("$n$ & layout & $P\\times t$ & scatter & bcast & compute & gather & "
                   "end-to-end & one node, same $P\\times t$ & ratio \\\\\\midrule")
        for n in mn_sizes:
            for s in sorted([s for s in mn if s["n"] == n], key=lambda s: (s["threads"], s["ranks"])):
                one = (get("strong", "mpi_blocked", n, s["ranks"]) if s["threads"] == 1 else
                       get("hybrid", "mpi_blocked_omp", n, s["ranks"], s["threads"]))
                lay = " + ".join(h.split(":")[1] for h in s["hosts"].split("+"))
                tex.append(f"{n} & {lay} & {s['ranks']}$\\times${s['threads']} & "
                           + " & ".join(fmt_t(s[f"{ph}_median_s"]) for ph in PHASES)
                           + f" & {fmt_t(s['median_s'])} {{\\scriptsize({s['rel_iqr_pct']:.0f})}} & "
                           + (f"{fmt_t(one['median_s'])} & {s['median_s'] / one['median_s']:.1f}"
                              if one else "-- & --") + " \\\\")
            tex.append("\\addlinespace[2pt]")
        tex.append("\\bottomrule\\end{tabular}}")
        tex.append("\\newcommand{\\MultinodeTransferTable}{")
        tex.append("\\begin{tabular}{r l r r r r r}\\toprule")
        tex.append("$n$ & layout & \\multicolumn{2}{c}{To the remote node (MB)} & "
                   "\\multicolumn{2}{c}{Effective rate (MB/s)} & remote WS max (MB) \\\\"
                   "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}")
        tex.append(" & & scatter + gather & bcast & scatter & bcast & \\\\\\midrule")
        for n in mn_sizes:
            for s in sorted([s for s in mn if s["n"] == n], key=lambda s: (s["threads"], s["ranks"])):
                lay = " + ".join(h.split(":")[1] for h in s["hosts"].split("+"))
                host0 = s["hosts"].split("+")[0].split(":")[0]
                rr = [float(r["peak_working_set_bytes"]) for r in ranks
                      if r["experiment"] == "multinode" and int(r["n"]) == n
                      and int(r["ranks"]) == s["ranks"] and int(r["threads"]) == s["threads"]
                      and r["host"] != host0]
                sc = s["bytes_scatter_local"] + s["bytes_scatter_remote"]
                bc = s["bytes_bcast_local"] + s["bytes_bcast_remote"]
                thr = "" if s["threads"] == 1 else f" ($t={s['threads']}$)"
                tex.append(f"{n} & {lay}{thr} & "
                           f"{2 * s['bytes_scatter_remote'] / 1e6:.0f} & {s['bytes_bcast_remote'] / 1e6:.0f} & "
                           f"{sc / s['scatter_median_s'] / 1e6:.0f} & {bc / s['bcast_median_s'] / 1e6:.0f} & "
                           + (f"{max(rr) / 1e6:.0f}" if rr else "--") + " \\\\")
            tex.append("\\addlinespace[2pt]")
        tex.append("\\bottomrule\\end{tabular}}")

        fig, axes = plt.subplots(1, len(mn_sizes), figsize=(3.6 * len(mn_sizes), 3.5), sharey=False)
        axes = np.atleast_1d(axes)
        for ax, n in zip(axes, mn_sizes):
            lst = sorted([s for s in mn if s["n"] == n], key=lambda s: (s["threads"], s["ranks"]))
            labels, pairs = [], []
            for s in lst:
                one = (get("strong", "mpi_blocked", n, s["ranks"]) if s["threads"] == 1 else
                       get("hybrid", "mpi_blocked_omp", n, s["ranks"], s["threads"]))
                labels.append(f"{s['ranks']}×{s['threads']}")
                pairs.append((one, s))
            x = np.arange(len(lst))
            for off, idx, lab, hatch in ((-0.19, 0, "one node", None), (0.19, 1, "two nodes", "//")):
                bottom = np.zeros(len(lst))
                for ph in PHASES:
                    v = np.array([p[idx][f"{ph}_median_s"] if p[idx] else np.nan for p in pairs])
                    ax.bar(x + off, v, bottom=bottom, width=0.36, color=PHASE_COLORS[ph],
                           hatch=hatch, edgecolor="white", linewidth=0.8,
                           label=ph if idx == 1 else None)
                    bottom += np.nan_to_num(v)
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_yscale("log")
            style(ax, "P × t (left bar: one node, hatched: two nodes)",
                  "median time per phase (s), stacked" if n == mn_sizes[0] else "", f"n = {n}")
        axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
        fig.savefig(os.path.join(fig_dir, "fig_multinode.png"))
        plt.close(fig)

    with open(os.path.join(sum_dir, "tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")
    print(f"wrote {sum_dir} and {fig_dir}")


if __name__ == "__main__":
    main()
