"""Correctness of every benchmarked configuration, in two steps (as in Assignment 3).

1. Reference check. The result of the last repetition of the configurations selected in the
   config (basic_ijk, blocked_seq, mpi_blocked with P = 1 and 16, every weak-scaling run) is
   dumped and compared with NumPy's A @ B using the componentwise forward-error bound of a
   length-n dot product in binary64, |C_hat - C| <= gamma_n (|A| |B|),
   gamma_n = n u / (1 - n u), u = 2^-53 [Higham 2002, 3.5]. Implementation and reference both
   satisfy it, so the check is |C_impl - C_ref| <= 2 gamma_n (|A| |B|) element-wise.
   Dumps of the same n are also compared bitwise with each other.  -> results/validation.csv

2. Bitwise check of every run. The Assignment 3 and MPI programs print a 64-bit FNV-1a hash
   of their result C. Every configuration must print the hash of the validated result for
   its n, all measured repetitions must print the same checksum, and the requested OpenMP
   team size must have been used.  -> results/hash_check.csv

    python scripts/validate_outputs.py --data DIR --outputs DIR [--results results]
"""
import argparse
import csv
import os

import numpy as np

U = 2.0 ** -53


def gamma(n):
    return n * U / (1 - n * U)


def read_dense(path, n):
    return np.fromfile(path, dtype="<f8").reshape(n, n)


def dump_path(outputs, r):
    n = r["n"]
    if r["program"] == "distributed":
        name = f"{r['method']}_n{n}_P{r['ranks']}_t{r['threads']}.bin"
    else:
        name = f"{r['method']}_n{n}.bin"
    return os.path.join(outputs, r["experiment"], name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()

    meas = list(csv.DictReader(open(os.path.join(args.results, "raw", "measurements.csv"))))
    runs = [r for r in csv.DictReader(open(os.path.join(args.results, "raw", "runs.csv")))
            if r["status"] == "ok"]
    key_fields = ["experiment", "program", "method", "n", "ranks", "threads", "hosts", "barriers"]
    checks = {}
    for r in meas:
        if r["phase"] == "measure":
            checks.setdefault(tuple(r[k] for k in key_fields), set()).add(r["checksum"])

    # ---------- 1. reference check of the dumped results ----------
    rows, ref_hash = [], {}
    dumped = [r for r in runs if os.path.exists(dump_path(args.outputs, r))]
    for n in sorted({int(r["n"]) for r in dumped}):
        A = read_dense(os.path.join(args.data, f"A_{n}.bin"), n)
        B = read_dense(os.path.join(args.data, f"B_{n}.bin"), n)
        ref = A @ B
        bound = 2 * gamma(n) * (np.abs(A) @ np.abs(B))
        results = {}
        n_rows = []
        for r in [r for r in dumped if int(r["n"]) == n]:
            label = (f"{r['experiment']}/{r['method']}"
                     + (f"/P{r['ranks']}t{r['threads']}" if r["program"] == "distributed" else ""))
            C = read_dense(dump_path(args.outputs, r), n)
            err = np.abs(C - ref)
            results[label] = C
            ok = bool((err <= bound).all())
            n_rows.append({"n": n, "experiment": r["experiment"], "method": r["method"],
                           "ranks": r["ranks"], "threads": r["threads"],
                           "reference": "numpy dense A@B", "max_abs_error": f"{err.max():.3e}",
                           "max_error_over_bound":
                               f"{(err / np.where(bound > 0, bound, 1)).max():.3e}",
                           "within_tolerance": ok, "hash_c": r["hash_c"], "label": label,
                           "bitwise_equal_to": ""})
            if ok and r["hash_c"]:
                ref_hash.setdefault(n, set()).add(r["hash_c"])
            del err
        for row in n_rows:
            row["bitwise_equal_to"] = " ".join(sorted(
                m for m in results if m != row["label"]
                and np.array_equal(results[m], results[row["label"]])))
        print(f"n={n:5d}: " + ", ".join(f"{r['label']}={r['within_tolerance']} "
                                         f"(err/bound {r['max_error_over_bound']})"
                                         for r in n_rows), flush=True)
        rows += n_rows
        del A, B, ref, bound, results
    with open(os.path.join(args.results, "validation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---------- 2. bitwise check of every configuration ----------
    hrows = []
    for r in runs:
        n = int(r["n"])
        expected = ref_hash.get(n, set())
        cks = checks.get(tuple(r[k] for k in key_fields), set())
        if r["program"] == "matmul":  # no hash printed: bitwise comparison of its dump
            v = [x for x in rows if x["n"] == n and x["method"] == "basic_ijk"]
            bitwise = bool(v) and v[0]["within_tolerance"] and v[0]["bitwise_equal_to"] != ""
        else:
            bitwise = len(expected) == 1 and r["hash_c"] in expected
        hrows.append({**{k: r[k] for k in key_fields}, "hash_c": r["hash_c"],
                      "validated_hash": " ".join(sorted(expected)),
                      "bitwise_equal_to_validated": bitwise,
                      "checksums_consistent_across_reps": len(cks) == 1,
                      "team_size_ok": r["team_size_ok"] == "True"})
    with open(os.path.join(args.results, "hash_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hrows[0].keys()))
        w.writeheader()
        w.writerows(hrows)
    bad = [h for h in hrows if not (h["bitwise_equal_to_validated"]
                                    and h["checksums_consistent_across_reps"] and h["team_size_ok"])]
    print(f"{len(hrows)} configurations: {len(hrows) - len(bad)} bitwise identical to the validated "
          f"result with consistent checksums and the requested team size")
    for h in bad:
        print("  FAILED:", h)
    failed = [r for r in rows if not r["within_tolerance"]]
    if failed or bad:
        raise SystemExit(f"{len(failed)} reference failures, {len(bad)} bitwise/team failures")


if __name__ == "__main__":
    main()
