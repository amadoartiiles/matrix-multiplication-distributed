"""Compile the three programs of config "c.programs" into build/.

    python scripts/build.py [--config config/benchmark_config.json]

  build/distributed  c/distributed.c, linked with MS-MPI (msmpi.lib) and psapi
  build/parallel     c/baselines/parallel.c (Assignment 3, unchanged)
  build/matmul       c/baselines/matmul.c   (Assignment 1, unchanged)

The MS-MPI SDK location is taken from the MSMPI_INC / MSMPI_LIB64 environment variables
(set by the SDK installer) or from the config. The GCC vectorisation report
(-fopt-info-vec-optimized) of distributed.c and parallel.c is written to
results/vectorization_report.txt as evidence that the local kernels are vectorised the
same way as in Assignment 3.
"""
import argparse
import json
import os
import re
import subprocess
import sys

EXE = ".exe" if sys.platform == "win32" else ""


def run(cmd, **kw):
    print("$", " ".join(cmd))
    return subprocess.run(cmd, check=True, **kw)


def kernel_of_line(src_lines, line):
    for l in range(line - 1, -1, -1):
        m = re.match(r"^(?:KERNEL|static|int)\b[^(]*?(\w+)\(", src_lines[l])
        if m:
            return m.group(1)
    return "?"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/benchmark_config.json")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)
    os.makedirs("build", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    cc = os.environ.get("CC", cfg["c"]["compiler"])
    inc = os.environ.get("MSMPI_INC", cfg["mpi"]["include"])
    lib = os.environ.get("MSMPI_LIB64", cfg["mpi"]["lib"])
    report = []
    for name, p in cfg["c"]["programs"].items():
        mpi_inc = [f"-I{inc}"] if p["mpi"] else []
        mpi_lib = [f"-L{lib}"] if p["mpi"] else []
        run([cc, *p["flags"], *mpi_inc, "-o", f"build/{p['exe']}{EXE}", p["source"], *mpi_lib,
             *p["libs"]])
        if "-fopenmp" not in p["flags"]:
            continue
        res = subprocess.run([cc, *p["flags"], *mpi_inc, "-fopt-info-vec-optimized", "-c",
                              p["source"], "-o", os.devnull], capture_output=True, text=True,
                             check=True)
        src = open(p["source"]).read().splitlines()
        loops = []
        for l in res.stderr.splitlines():
            m = re.match(re.escape(p["source"]) + r":(\d+):", l)
            if "basic block" not in l and m:
                loops.append(f"{l}   [{kernel_of_line(src, int(m.group(1)))}]")
        report.append(f"== {p['source']}: {' '.join(p['flags'])} ==\n"
                      + ("\n".join(loops) if loops else "(no loop vectorised)") + "\n")
    with open("results/vectorization_report.txt", "w") as f:
        f.write("Loop vectorisation reported by GCC (-fopt-info-vec-optimized; basic-block\n"
                "vectorisation lines omitted); the kernel containing each loop is in brackets.\n\n"
                + "\n".join(report))
    print("wrote results/vectorization_report.txt")


if __name__ == "__main__":
    main()
