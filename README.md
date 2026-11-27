# Assignment 4 — Distributed Matrix Multiplication

BIG DATA · Grado en Ciencia e Ingeniería de Datos · ULPGC · 2026-2027

Research question: **how does a distributed (MPI) dense matrix multiplication scale with the
number of processes and machines, and how much of its time is computation, communication and
framework overhead compared with the sequential and shared-memory (OpenMP) versions of
Assignment 3?**

The report is in `report/` (`report.tex` → `report.pdf`).

## Reused material from Assignments 1–3

* `c/baselines/matmul.c`: the Assignment 1 C program (basic i-j-k triple loop), unchanged,
  from <https://github.com/amadoartiiles/matrix-multiplication-studies> (commit `441ae4d`).
* `c/baselines/parallel.c`, `c/baselines/common.h`: the Assignment 3 program (validated
  `blocked_seq` and `blocked_omp`), unchanged, from
  <https://github.com/amadoartiiles/matrix-multiplication-parallel> (commit `319d6db`).
  `common.h` (timer, file I/O, checksum, FNV-1a hash) is also used by the MPI program.
* The local kernel of the MPI program is the Assignment 2/3 cache-blocked kernel (tile 64) with
  the loop bodies unchanged; only the row loop runs over the local block.
* Inputs: the Assignment 1 generator, seed (20261012) and file format; `generate_inputs.py
  --check-earlier` verified that the files are byte-identical to the Assignment 1, 2 and 3
  inputs for every shared size (recorded in the manifest).
* Driver, memory metric, error bound, budgets and repetition protocol follow the earlier
  scripts.

## Repository layout

```
c/distributed.c               MPI program: row-block scatter, B broadcast, local blocked kernel
                              (sequential or OpenMP), gather; phase timers; self test
c/baselines/                  Assignment 1 and 3 programs, unchanged (baselines)
config/benchmark_config.json  sizes, rank/thread counts, experiments, budgets, MPI settings
scripts/generate_inputs.py    dense inputs (Assignment 1 generator) + data/manifest.json
                              (copy committed as results/input_manifest.json)
scripts/build.py              builds build/{distributed,parallel,matmul}; vectorisation report
scripts/run_benchmarks.py     driver: self tests, one launch per configuration, memory, limits
scripts/validate_outputs.py   NumPy reference check + bitwise (hash) check of every run
scripts/collect_env.py        hardware / software description -> results/environment.json
scripts/analyze.py            summary tables, speed-up / efficiency, figures
scripts/run_campaign.sh       the single-node campaign in one command (keeps Windows awake)
scripts/make_node_bundle.py   two-node experiment: copies the executable + DLLs to C:\mm4
scripts/setup_node.ps1        two-node experiment: firewall rules, machine description, smpd
scripts/run_multinode.ps1     two-node experiment: cross-machine self test, then the experiment
scripts/cleanup_node.ps1      two-node experiment: removes rules, temporary user and C:\mm4
scripts/keep_awake.ps1        keeps Windows awake during the campaign
results/input_manifest.json   SHA-256 of every input and comparison with Assignments 1-3
results/raw/                  raw measurements (measurements.csv, runs.csv, ranks.csv)
results/summary/              summary.csv, speedup.csv, weak.csv, limits.csv, tables.tex
results/figures/              PNG figures used in the report
results/validation.csv        reference check; results/hash_check.csv bitwise check of every run
results/selftest.txt          known-answer tests of every program (MPI with P = 1, 2, 3, 4, 7, 16)
results/vectorization_report.txt  GCC -fopt-info-vec output (local kernels are vectorised)
report/                       LaTeX source and PDF of the report
```

## Requirements (versions used for the reported results)

| Component | Version |
|---|---|
| OS | Windows 11 Home 10.0.26300 |
| MPI | Microsoft MPI 10.1.12498 (runtime `Microsoft.msmpi` + SDK `Microsoft.msmpisdk`, winget) |
| C compiler | GCC 16.2.0 (MinGW-w64 x86_64-ucrt-posix-seh, WinLibs build), libgomp (OpenMP 5.1) |
| Python (scripts only) | CPython 3.11.9 in a virtual environment (`.venv`) |
| Python packages | numpy 2.2.5, scipy 1.17.1, matplotlib 3.10.1, psutil 7.2.2 |

The benchmarked programs are plain C11 (+ OpenMP, + MPI) without numerical libraries. NumPy is
used only to generate the inputs and as the correctness reference.

## Reproduce everything

From the repository root (Git Bash), **on AC power**:

```bash
winget install Microsoft.msmpi Microsoft.msmpisdk      # once (administrator)
py -3.11 -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt
bash scripts/run_campaign.sh "$HOME/mm4_work"          # inputs, build, benchmarks, validation, analysis
cd report && pdflatex report.tex && pdflatex report.tex
```

or step by step:

```bash
PY=.venv/Scripts/python; DATA=$HOME/mm4_work/data; OUT=$HOME/mm4_work/outputs
$PY scripts/generate_inputs.py --data $DATA                      # 1. inputs (+ --check-earlier <manifests>)
$PY scripts/build.py                                             # 2. three programs
$PY scripts/run_benchmarks.py --data $DATA --outputs $OUT        # 3. single-node experiments
$PY scripts/validate_outputs.py --data $DATA --outputs $OUT      # 4. correctness
$PY scripts/collect_env.py                                       # 5. environment
$PY scripts/analyze.py                                           # 6. tables + figures
```

Individual program:

```bash
MPIEXEC="/c/Program Files/Microsoft MPI/Bin/mpiexec.exe"
"$MPIEXEC" -n 4 build/distributed.exe selftest
"$MPIEXEC" -n 8 build/distributed.exe bench --n 4096 --a $DATA/A_4096.bin --b $DATA/B_4096.bin \
    --threads 1 --affinity spread --reps 5
```

Follow-up run (22 Nov. 2026, after the campaign): the one-process configurations at
n = 4096 and 6144 measured again in new launches (experiment `repeat_p1`, not part of the
default set): `$PY scripts/run_benchmarks.py --data $DATA --outputs $OUT --experiments
repeat_p1 --no-selftest`, then steps 4 and 6.

## Two-node experiment

**Status: not executed.** MS-MPI could not start a job across the two workgroup PCs used
(the local `smpd` could not connect to the manager that the remote `smpd` starts on a
dynamic port, Windows error 1726), so `results/` contains no multinode measurements. The
steps below are kept for reproduction on machines where MS-MPI can launch across nodes.

Rank 0 runs on this laptop and is the only process that reads the inputs; the second machine
only needs the MS-MPI runtime and the executable at the same path.

1. On the second machine: `winget install Microsoft.msmpi` (runtime only).
2. Here: `$PY scripts/make_node_bundle.py` (copies `distributed.exe`, its MinGW DLLs and
   `setup_node.ps1` to `C:\mm4`); copy `C:\mm4` to `C:\mm4` on the second machine.
3. On **both** machines, in an administrator PowerShell:
   `powershell -ExecutionPolicy Bypass -File C:\mm4\setup_node.ps1` (firewall rules, machine
   description, then MS-MPI `smpd` in the foreground; keep the window open).
4. Here: `$PY scripts/run_benchmarks.py --data $DATA --outputs $OUT --experiments multinode
   --hosts <this-host> <other-host> --no-selftest`, then steps 4–6.
5. Clean-up: close the smpd windows, then in an administrator PowerShell run
   `powershell -ExecutionPolicy Bypass -File C:\mm4\cleanup_node.ps1` on the second machine
   (removes the firewall rules, `C:\mm4` and the MS-MPI runtime) and the same with
   `-KeepMsmpi` on this laptop.

## Fixed experimental settings

* Numeric type IEEE 754 binary64; row-major dense storage; tile size 64 (Assignments 2–3).
* GCC flags `-O2 -std=c11 -Wall -Wextra -fopenmp` for the MPI and Assignment 3 programs,
  `-O2 -std=c11 -Wall -Wextra` for the Assignment 1 program (no `-march`, no fast-math).
* Partitioning: 1-D row blocks, rank r gets ⌊n/P⌋ or ⌊n/P⌋+1 consecutive rows of A and C;
  every rank receives the whole of B (`MPI_Bcast`). Result collected on rank 0 (`MPI_Gatherv`).
* Every C[i][j] is accumulated in increasing k order from 0.0 in every program, so all
  programs, rank counts and thread counts give bitwise identical results (hash checked).
* Placement: ranks of a node and their threads are pinned by the program to disjoint logical
  processors in "spread" order (one per physical core first, then SMT siblings);
  `mpiexec` gets no affinity option. `MPI_THREAD_FUNNELED`; `OMP_DYNAMIC=FALSE`.
* Timed region (MPI): from a barrier with A and B in rank 0's memory to the full C in rank 0's
  memory: scatter, broadcast, compute (allocation + zeroing of the local C block + loops),
  gather, each phase closed by `MPI_Barrier`, timed with `MPI_Wtime` on rank 0. Inputs are
  read before timing; `MPI_Init` and the launch are measured separately.
  Baselines: allocation + zero initialisation of C + loops (Assignments 1–3).
* 1 warm-up + 5 measured repetitions per configuration, one launch per configuration.
* Speed-up S = median T(blocked_seq) / median T, efficiency E = S / (P·t).
* Budgets: 300 s per multiplication, 4 GB peak working set per process, 10 GB per node.
* Memory metric: peak working set of every process (Windows `PeakWorkingSetSize`, reported
  by each rank with `GetProcessMemoryInfo`, psutil for the baselines).

## Raw data format

`results/raw/measurements.csv`:
`experiment,program,method,n,ranks,threads,hosts,barriers,block,phase,rep,inner,time_per_mult_s,scatter_s,bcast_s,compute_s,gather_s,compute_min_s,compute_max_s,checksum`
(`phase` is `warmup` or `measure`; phase columns are empty for the baselines and for runs
without phase barriers; `compute_min/max_s` are over the ranks). Numeric type (`float64`) and
representation (dense row-major) are the same in every row and explicit in `summary.csv`.

`results/raw/runs.csv`: one row per configuration: status (`ok`, `timeout`, `memory_limit`,
`error`, `skipped`), wall time of the launch, nodes, peak working set (max process, sum of
ranks, sampled node total), placement, team size check, `MPI_Init` time, logical bytes sent
by each phase to ranks on the same node / other nodes, hash of C.

`results/raw/ranks.csv`: one row per MPI rank: host (`MPI_Get_processor_name`, replaced by
`node0` in the published file), rows, OpenMP team, cores used, peak
working set and private bytes, logical processors, compute time of every repetition.

## Use of generative AI

Claude (Anthropic), through Claude Code, assisted with writing and debugging the C program
and Python scripts, running the measurement campaign and drafting the report. All measurements
in `results/` come from actually running the code on the machines described in
`results/environment.json` and in the report, and every number in the report was checked
against them.
