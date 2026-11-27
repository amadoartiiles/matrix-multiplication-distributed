"""Benchmark driver: runs every configuration of the selected experiments as a separate launch.

Same protocol as the Assignment 1-3 drivers. Three programs are launched:
  * build/matmul       (Assignment 1, basic ijk)            -> one process
  * build/parallel     (Assignment 3, blocked_seq / _omp)   -> one process, OMP_NUM_THREADS=p
  * build/distributed  (this assignment, MPI)               -> mpiexec -n P (one node) or
                                                               mpiexec -hosts K h1 P1 h2 P2 ...
For each configuration the driver reads the CSV rows of every warm-up and measured
repetition and the "# key,value" comment lines, samples with psutil the peak working set of
every local process of the launch (and their sum, the memory of the node), stops the launch
if one multiplication exceeds the time limit or the memory budget, and then skips larger
sizes of the same configuration.

Outputs (in --out, default results/):
  raw/measurements.csv  every timing row (with the phase times of the MPI program)
  raw/runs.csv          one row per configuration: status, memory, bytes, placement, hash
  raw/ranks.csv         one row per MPI rank: host, rows, memory, placement, compute times
  selftest.txt          known-answer self tests of every program (MPI with several P)
Result matrices selected in the config go to --outputs (for validate_outputs.py).

    python scripts/run_benchmarks.py --data DIR --outputs DIR [--experiments strong]
             [--sizes 2048] [--ranks 1 8] [--reps 3] [--hosts HOST1 HOST2] [--resume]
"""
import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

import psutil

EXE = ".exe" if sys.platform == "win32" else ""
CONFIG_FIELDS = ["experiment", "program", "method", "n", "ranks", "threads", "hosts",
                 "barriers", "block"]
ROW_FIELDS = ["phase", "rep", "inner", "time_per_mult_s", "scatter_s", "bcast_s", "compute_s",
              "gather_s", "compute_min_s", "compute_max_s", "checksum"]
MEAS_FIELDS = [*CONFIG_FIELDS, *ROW_FIELDS]
RUN_FIELDS = ["timestamp", *CONFIG_FIELDS, "status", "exit_code", "warmup_runs",
              "measured_rows", "inner", "wall_time_s", "nodes", "remote_hosts",
              "peak_working_set_bytes", "peak_private_bytes", "sum_rank_peak_ws_bytes",
              "node_ws_sampled_bytes", "peak_os_threads", "team_size_ok", "oversubscribed",
              "distinct_cores", "placement", "mpi_init_max_s", "bytes_scatter_local",
              "bytes_scatter_remote", "bytes_bcast_local", "bytes_bcast_remote",
              "bytes_gather_local", "bytes_gather_remote", "hash_c", "note"]
RANK_FIELDS = ["experiment", "method", "n", "ranks", "threads", "hosts", "barriers", "rank",
               "host", "local_rank", "local_size", "rows", "team", "distinct_cores",
               "peak_working_set_bytes", "peak_private_bytes", "placement",
               "compute_s_per_rep"]


def host_label(layout, hosts):
    """'local' for a single-node run, else 'host1:P1+host2:P2'."""
    if layout is None:
        return "local"
    return "+".join(f"{h}:{p}" for h, p in zip(hosts, layout))


def build_jobs(cfg, experiments, data, outputs, hosts):
    """Configurations in execution order: n ascending, then the order of the config."""
    jobs = []
    for exp_name in experiments:
        exp = cfg["experiments"][exp_name]
        exp_hosts = hosts or exp.get("hosts", [])
        todo = []
        for run in exp["runs"]:
            prog = run["program"]
            barriers = 0 if run.get("no_phase_barriers") else 1
            if prog != "distributed":
                for n in run["sizes"]:
                    for p in run.get("threads", [1]):
                        todo.append((n, run, 1, p, None, barriers))
            elif "rank_thread_pairs" in run:
                for n in run["sizes"]:
                    for P, t in run["rank_thread_pairs"]:
                        todo.append((n, run, P, t, None, barriers))
            elif "size_rank_pairs" in run:
                for n, P in run["size_rank_pairs"]:
                    for t in run["threads"]:
                        todo.append((n, run, P, t, None, barriers))
            elif "layouts" in run:
                if not exp_hosts:
                    sys.exit(f"experiment {exp_name} needs host names (config 'hosts' or --hosts)")
                for n in run["sizes"]:
                    for layout in run["layouts"]:
                        for t in run["threads"]:
                            todo.append((n, run, sum(layout), t, layout, barriers))
            else:
                for n in run["sizes"]:
                    for P in run["ranks"]:
                        for t in run["threads"]:
                            todo.append((n, run, P, t, None, barriers))
        order = {id(r): i for i, r in enumerate(exp["runs"])}
        todo.sort(key=lambda x: (x[0], order[id(x[1])]))
        for n, run, P, t, layout, barriers in todo:
            prog, method = run["program"], run["method"]
            hl = host_label(layout, exp_hosts)
            dump = None
            if (run.get("dump") or run.get("dump_all") or P in run.get("dump_ranks", [])):
                tag = f"{method}_n{n}_P{P}_t{t}" if prog == "distributed" else f"{method}_n{n}"
                dump = os.path.join(outputs, exp_name, tag + ".bin")
            jobs.append({"experiment": exp_name, "program": prog, "method": method, "n": n,
                         "ranks": P, "threads": t, "hosts": hl, "barriers": barriers,
                         "block": cfg["block_size"], "layout": layout,
                         "host_names": exp_hosts, "data": data,
                         "a": os.path.join(data, f"A_{n}.bin"),
                         "b": os.path.join(data, f"B_{n}.bin"), "dump": dump,
                         "reps": exp.get("measured_repetitions")})
    return jobs


def command(job, cfg, warmup, reps):
    exe = os.path.join("build", cfg["c"]["programs"][job["program"]]["exe"] + EXE)
    common = ["--warmup", str(warmup), "--reps", str(reps)]
    if job["program"] == "matmul":
        cmd = [exe, "bench", "--n", str(job["n"]), "--data", job["data"], *common,
               "--min-batch-time", str(cfg["min_batch_time_s"])]
    elif job["program"] == "parallel":
        cmd = [exe, "bench", "--method", job["method"], "--n", str(job["n"]), "--a", job["a"],
               "--b", job["b"], "--threads", str(job["threads"]), "--affinity", "spread",
               "--block", str(job["block"]), *common,
               "--min-batch-time", str(cfg["min_batch_time_s"])]
    else:
        mpiexec = cfg["mpi"]["mpiexec"]
        if job["layout"] is None:
            launch = [mpiexec, "-n", str(job["ranks"])]
        else:
            # Same executable path on every machine (copied there beforehand); rank 0 runs
            # on the first host (this machine), which is the only one that reads the inputs.
            exe = cfg["mpi"]["multinode_exe"]
            launch = [mpiexec, "-hosts", str(len(job["layout"]))]
            for h, p in zip(job["host_names"], job["layout"]):
                launch += [h, str(p)]
            launch += cfg["mpi"].get("multinode_extra_args", [])
        cmd = [*launch, exe, "bench", "--n", str(job["n"]), "--a", os.path.abspath(job["a"]),
               "--b", os.path.abspath(job["b"]), "--threads", str(job["threads"]),
               "--affinity", "spread", "--block", str(job["block"]), *common]
        if not job["barriers"]:
            cmd.append("--no-phase-barriers")
    if job["dump"]:
        cmd += ["--dump", os.path.abspath(job["dump"])]
    return cmd


def tree(proc):
    try:
        return [proc, *proc.children(recursive=True)]
    except psutil.Error:
        return [proc]


def sample(proc):
    """Max peak working set and peak private bytes over the processes of the launch, the
    sum of their current working sets, and the max OS thread count of one process."""
    peak_ws = peak_priv = node_ws = threads = 0
    for p in tree(proc):
        try:
            mi = p.memory_info()
            peak_ws = max(peak_ws, getattr(mi, "peak_wset", mi.rss))
            peak_priv = max(peak_priv, getattr(mi, "peak_pagefile", getattr(mi, "vms", 0)))
            node_ws += mi.rss
            threads = max(threads, p.num_threads())
        except psutil.Error:
            pass
    return peak_ws, peak_priv, node_ws, threads


def kill_tree(proc):
    for p in reversed(tree(proc)):
        try:
            p.kill()
        except psutil.Error:
            pass


def to_row(job, prog_row):
    """Program CSV row -> labelled measurement row (MEAS_FIELDS)."""
    cfg_part = [job[k] for k in CONFIG_FIELDS]
    if job["program"] == "distributed":
        # method,n,ranks,threads,phase,rep,total,scatter,bcast,compute,gather,cmin,cmax,checksum
        r = prog_row
        return cfg_part + [r[4], r[5], 1, r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13]]
    # matmul:   language,n,phase,rep,inner,batch,time,checksum
    # parallel: method,n,threads,phase,rep,inner,batch,time,checksum
    r = prog_row[2:] if job["program"] == "matmul" else prog_row[3:]
    return cfg_part + [r[0], r[1], r[2], r[4], "", "", "", "", "", "", r[5]]


def run_config(job, cfg, warmup, reps):
    cmd = command(job, cfg, warmup, reps)
    limit = cfg["time_limit_per_multiplication_s"]
    budget_proc = cfg["memory_budget_bytes_per_process"]
    budget_node = cfg["memory_budget_bytes_per_node"]
    interval = cfg["memory_sampling_interval_s"]
    if job["dump"]:
        os.makedirs(os.path.dirname(job["dump"]), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(job["threads"]), OMP_DYNAMIC="FALSE")
    for var in ("OMP_PROC_BIND", "OMP_PLACES", "OMP_WAIT_POLICY", "GOMP_SPINCOUNT"):
        env.pop(var, None)

    start = time.perf_counter()
    popen = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             env=env)
    proc = psutil.Process(popen.pid)
    lines = queue.Queue()
    threading.Thread(target=lambda: [lines.put(l) for l in popen.stdout], daemon=True).start()
    errs = []
    threading.Thread(target=lambda: errs.extend(popen.stderr), daemon=True).start()

    rows, comments, ranks = [], [], []

    def drain():
        try:
            while True:
                line = lines.get_nowait().strip()
                if line.startswith("#"):
                    comments.append(line[1:].strip())
                elif line.startswith("@rank,"):
                    ranks.append(line.split(",")[1:])
                elif line and line.split(",")[4 if job["program"] == "distributed" else
                                                (2 if job["program"] == "matmul" else 3)] in (
                        "warmup", "measure"):
                    rows.append(line.split(","))
        except queue.Empty:
            pass

    peak_ws = peak_priv = node_ws = peak_threads = 0
    last_progress = time.perf_counter()
    status, note = "ok", ""
    while True:
        ws, priv, nws, nt = sample(proc)
        peak_ws, peak_priv = max(peak_ws, ws), max(peak_priv, priv)
        node_ws, peak_threads = max(node_ws, nws), max(peak_threads, nt)
        before = len(rows)
        drain()
        if len(rows) > before:
            last_progress = time.perf_counter()
        if popen.poll() is not None:
            break
        if peak_ws > budget_proc or node_ws > budget_node:
            status = "memory_limit"
            note = (f"peak working set of a process > {budget_proc} bytes" if peak_ws > budget_proc
                    else f"working set of the node > {budget_node} bytes")
            kill_tree(proc)
            break
        if time.perf_counter() - last_progress > limit:
            status, note = "timeout", f"no multiplication finished within {limit} s"
            kill_tree(proc)
            break
        time.sleep(interval)
    popen.wait()
    wall = time.perf_counter() - start
    time.sleep(0.2)
    drain()
    if status == "ok" and popen.returncode != 0:
        status, note = "error", "".join(errs).strip().replace("\n", " ")[:300]

    extra = {}
    for c in comments:
        parts = c.split(",")
        extra.update(dict(zip(parts[0::2], parts[1::2])))
    labelled = [to_row(job, r) for r in rows]
    measured = [r for r in labelled if r[len(CONFIG_FIELDS)] == "measure"]
    rank_rows = []
    for r in ranks:
        # rank,host,local_rank,local_size,rows,team,cores,ws,priv,placement,compute_per_rep
        rank_rows.append([job["experiment"], job["method"], job["n"], job["ranks"],
                          job["threads"], job["hosts"], job["barriers"], *r])
    if job["program"] == "distributed":
        mem_ws = max((float(r[7]) for r in ranks), default=0)
        mem_priv = max((float(r[8]) for r in ranks), default=0)
        sum_ws = sum(float(r[7]) for r in ranks)
        cores = ";".join(r[6] for r in ranks)
        place = "|".join(r[9] for r in ranks)
        team_ok = extra.get("team_size_ok", "") == "1"
        oversub = extra.get("oversubscribed", "") == "1"
    else:
        mem_ws, mem_priv, sum_ws = peak_ws, peak_priv, peak_ws
        cores, place = extra.get("distinct_cores", ""), extra.get("placement", "")
        team = extra.get("team_size_in_kernel", "")
        team_ok = job["program"] == "matmul" or team == str(
            job["threads"] if job["method"].endswith("_omp") else 1)
        oversub = job["threads"] > psutil.cpu_count(logical=True)
    run = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **{k: job[k] for k in CONFIG_FIELDS},
        "status": status, "exit_code": popen.returncode, "warmup_runs": warmup,
        "measured_rows": len(measured), "inner": measured[0][len(CONFIG_FIELDS) + 2] if measured else "",
        "wall_time_s": f"{wall:.3f}", "nodes": extra.get("nodes", 1),
        "remote_hosts": extra.get("remote_hosts", 0),
        "peak_working_set_bytes": int(mem_ws), "peak_private_bytes": int(mem_priv),
        "sum_rank_peak_ws_bytes": int(sum_ws), "node_ws_sampled_bytes": node_ws,
        "peak_os_threads": peak_threads, "team_size_ok": team_ok, "oversubscribed": oversub,
        "distinct_cores": cores, "placement": place,
        "mpi_init_max_s": extra.get("mpi_init_max_s", ""),
        **{k: extra.get(k, "") for k in RUN_FIELDS if k.startswith("bytes_")},
        "hash_c": extra.get("hash_c", ""), "note": note,
    }
    return run, labelled, rank_rows


def append_csv(path, fields, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(fields)
        w.writerows(rows)


def selftests(cfg, out_dir, rank_counts):
    progs = cfg["c"]["programs"]
    with open(os.path.join(out_dir, "selftest.txt"), "w") as log:
        cmds = [(f"{name}", [os.path.join("build", p["exe"] + EXE), "selftest"])
                for name, p in progs.items() if not p["mpi"]]
        exe = os.path.join("build", progs["distributed"]["exe"] + EXE)
        cmds += [(f"distributed P={P}", [cfg["mpi"]["mpiexec"], "-n", str(P), exe, "selftest"])
                 for P in rank_counts]
        for name, cmd in cmds:
            res = subprocess.run(cmd, capture_output=True, text=True)
            log.write(f"== {name}: {' '.join(cmd)} ==\n{res.stdout}\n")
            print(f"[selftest] {name}: {'PASSED' if res.returncode == 0 else 'FAILED'}", flush=True)
            if res.returncode != 0:
                sys.exit(f"self test failed for {name}:\n{res.stdout}{res.stderr}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    parser.add_argument("--data", default="data")
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--out", default="results")
    parser.add_argument("--experiments", nargs="*",
                        default=["baselines", "strong", "hybrid", "weak", "barriers"])
    parser.add_argument("--sizes", type=int, nargs="*")
    parser.add_argument("--methods", nargs="*")
    parser.add_argument("--ranks", type=int, nargs="*")
    parser.add_argument("--reps", type=int)
    parser.add_argument("--hosts", nargs="*", help="host names for multi-node experiments; "
                        "the first one must be this machine (rank 0)")
    parser.add_argument("--no-selftest", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="skip configurations that already have status ok in runs.csv")
    parser.add_argument("--allow-battery", action="store_true")
    args = parser.parse_args()
    battery = psutil.sensors_battery()
    if battery and not battery.power_plugged and not args.allow_battery:
        sys.exit("not on AC power: connect the charger (or pass --allow-battery)")

    with open(args.config) as f:
        cfg = json.load(f)
    reps = args.reps or cfg["measured_repetitions"]
    warmup = cfg["warmup_runs"]
    os.makedirs(os.path.join(args.out, "raw"), exist_ok=True)
    if not args.no_selftest:
        selftests(cfg, args.out, [1, 2, 3, 4, 7, 16])

    jobs = build_jobs(cfg, args.experiments, args.data, args.outputs, args.hosts)
    if args.sizes:
        jobs = [j for j in jobs if j["n"] in args.sizes]
    if args.methods:
        jobs = [j for j in jobs if j["method"] in args.methods]
    if args.ranks:
        jobs = [j for j in jobs if j["ranks"] in args.ranks]

    stopped = {}
    paths = {k: os.path.join(args.out, "raw", f"{k}.csv") for k in ("measurements", "runs", "ranks")}
    done = set()
    if args.resume and os.path.exists(paths["runs"]):
        done = {tuple(r[k] for k in CONFIG_FIELDS)
                for r in csv.DictReader(open(paths["runs"])) if r["status"] == "ok"}
    print(f"{len(jobs)} configurations", flush=True)
    for job in jobs:
        key = tuple(job[k] for k in CONFIG_FIELDS if k != "n")
        label = (f"{job['experiment']}/{job['method']} n={job['n']} P={job['ranks']} "
                 f"t={job['threads']} {job['hosts']}{'' if job['barriers'] else ' no-barriers'}")
        if tuple(str(job[k]) for k in CONFIG_FIELDS) in done:
            print(f"[done] {label}")
            continue
        if key in stopped:
            row = {k: "" for k in RUN_FIELDS}
            row.update({"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        **{k: job[k] for k in CONFIG_FIELDS}, "status": "skipped",
                        "measured_rows": 0,
                        "note": f"not attempted: {stopped[key]} at a smaller size"})
            append_csv(paths["runs"], RUN_FIELDS, [[row[k] for k in RUN_FIELDS]])
            print(f"[skip] {label}")
            continue
        print(f"[run ] {label} ...", flush=True)
        run, rows, rank_rows = run_config(job, cfg, warmup, args.reps or job["reps"] or reps)
        battery = psutil.sensors_battery()
        if battery and not battery.power_plugged:
            run["note"] = (run["note"] + " on battery power").strip()
            print("       WARNING: on battery power", flush=True)
        append_csv(paths["measurements"], MEAS_FIELDS, rows)
        append_csv(paths["runs"], RUN_FIELDS, [[run[k] for k in RUN_FIELDS]])
        if rank_rows:
            append_csv(paths["ranks"], RANK_FIELDS, rank_rows)
        t = sorted(float(r[len(CONFIG_FIELDS) + 3]) for r in rows
                   if r[len(CONFIG_FIELDS)] == "measure")
        med = f"median {t[len(t) // 2]:.4g} s" if t else ""
        print(f"       {run['status']} {med} peakWS {run['peak_working_set_bytes'] / 1e6:.0f} MB "
              f"sumWS {run['sum_rank_peak_ws_bytes'] / 1e6:.0f} MB nodes {run['nodes']} "
              f"{run['note']}", flush=True)
        if run["status"] != "ok":
            stopped[key] = run["status"]
        time.sleep(cfg["pause_between_runs_s"])


if __name__ == "__main__":
    main()
