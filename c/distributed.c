/*
 * Distributed dense matrix multiplication C = A B with MPI (MS-MPI), 1-D row-block
 * partitioning, on contiguous row-major IEEE 754 binary64 buffers.
 *
 * Data flow of one multiplication (rank 0 holds A and B in memory before timing):
 *   1. scatter  MPI_Scatterv: rank r receives its m_r = n/P (+1) consecutive rows of A
 *   2. bcast    MPI_Bcast: every rank receives the whole of B
 *   3. compute  every rank multiplies its m_r x n block of A by B with the cache-blocked
 *               kernel of Assignments 2 and 3 (t = 1: sequential kernel; t > 1: the OpenMP
 *               kernel with t threads), allocating and zeroing its m_r x n block of C
 *   4. gather   MPI_Gatherv: the row blocks of C are collected in an n x n buffer on rank 0
 * By default an MPI_Barrier closes every phase, so the four phase times do not overlap and
 * add up to the end-to-end time (--no-phase-barriers measures the end-to-end time without
 * the three inner barriers).
 *
 * Every C[i][j] still accumulates its n products in increasing k order starting from 0.0,
 * exactly as in the sequential kernels, so the result is bitwise identical to
 * blocked_seq / blocked_omp / ijk for every rank count, thread count and block size
 * (checked by the self test and by the hash printed by every benchmark run).
 *
 * Usage (always under mpiexec):
 *   mpiexec -n P distributed selftest
 *   mpiexec -n P distributed bench --n N --a FILE --b FILE [--threads T] [--affinity none|spread]
 *            [--block BS] [--warmup W] [--reps R] [--no-phase-barriers] [--dump FILE]
 *
 * Bench output (stdout of rank 0): CSV rows
 *   "method,n,ranks,threads,phase,rep,total_s,scatter_s,bcast_s,compute_s,gather_s,
 *    compute_min_s,compute_max_s,checksum"
 * for every warm-up and measured repetition, and comment lines "# key,value,...".
 */
#include "baselines/common.h"

#include <mpi.h>
#include <omp.h>
#ifdef _WIN32
#include <psapi.h>
#endif

#define DEFAULT_BLOCK 64
#define MAX_LP 256
#define HOST_LEN 64
#define PLACE_LEN 192
#define MAX_N 46340 /* n*n must fit in an int MPI count */

/* Same conventions as c/baselines/parallel.c (Assignment 3). */
#define KERNEL __attribute__((noinline)) static
#ifdef MM_NO_SIMD
#define OMP_SIMD
#else
#define OMP_SIMD _Pragma("omp simd")
#endif

static int team_size_seen = 0;
static int world_rank = 0, world_size = 1;

/* ======================================================================
 * Kernels. mm_blocked_rows / mm_blocked_rows_omp are mm_blocked_seq / mm_blocked_omp of
 * Assignment 3 with one change: the row loop runs over the m rows of the local block
 * (m <= n) instead of n rows. The loop bodies are unchanged.
 * ====================================================================== */

/* Assignment 1 baseline (i-j-k). Used only as the reference of the self test. */
KERNEL double *mm_ijk(const double *A, const double *B, int n) {
    double *C = (double *)calloc((size_t)n * n, sizeof(double));
    if (C == NULL) return NULL;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < n; k++) {
                s += A[(size_t)i * n + k] * B[(size_t)k * n + j];
            }
            C[(size_t)i * n + j] = s;
        }
    }
    return C;
}

/* Local block: m x n block of A (row-major) times n x n B -> new m x n block of C. */
KERNEL double *mm_blocked_rows(const double *A, const double *B, int m, int n, int bs) {
    double *C = (double *)calloc((size_t)m * n + 1, sizeof(double)); /* +1: m may be 0 */
    if (C == NULL) return NULL;
    for (int ii = 0; ii < m; ii += bs) {
        const int iend = ii + bs < m ? ii + bs : m;
        for (int kk = 0; kk < n; kk += bs) {
            const int kend = kk + bs < n ? kk + bs : n;
            for (int jj = 0; jj < n; jj += bs) {
                const int jend = jj + bs < n ? jj + bs : n;
                for (int i = ii; i < iend; i++) {
                    double *Ci = C + (size_t)i * n;
                    for (int k = kk; k < kend; k++) {
                        const double a = A[(size_t)i * n + k];
                        const double *Bk = B + (size_t)k * n;
                        for (int j = jj; j < jend; j++) {
                            Ci[j] += a * Bk[j];
                        }
                    }
                }
            }
        }
    }
    return C;
}

/* The same with the row tiles of the local block shared among t OpenMP threads. */
KERNEL double *mm_blocked_rows_omp(const double *A, const double *B, int m, int n, int bs) {
    double *C = (double *)calloc((size_t)m * n + 1, sizeof(double));
    if (C == NULL) return NULL;
#pragma omp parallel
    {
        if (omp_get_thread_num() == 0) team_size_seen = omp_get_num_threads();
#pragma omp for schedule(static)
        for (int ii = 0; ii < m; ii += bs) {
            const int iend = ii + bs < m ? ii + bs : m;
            for (int kk = 0; kk < n; kk += bs) {
                const int kend = kk + bs < n ? kk + bs : n;
                for (int jj = 0; jj < n; jj += bs) {
                    const int jend = jj + bs < n ? jj + bs : n;
                    for (int i = ii; i < iend; i++) {
                        double *Ci = C + (size_t)i * n;
                        for (int k = kk; k < kend; k++) {
                            const double a = A[(size_t)i * n + k];
                            const double *Bk = B + (size_t)k * n;
                            OMP_SIMD
                            for (int j = jj; j < jend; j++) {
                                Ci[j] += a * Bk[j];
                            }
                        }
                    }
                }
            }
        }
    }
    return C;
}

/* ======================================================================
 * Thread placement: copied from c/baselines/parallel.c (Assignment 3), extended so that
 * the ranks that share a node use disjoint logical processors. Thread j of the local
 * rank l (rank index among the ranks of the same node) runs on order[(l*t + j) mod #LP].
 * ====================================================================== */
static int n_cores = 0, n_lp = 0;
static int core_of_lp[MAX_LP];
static int order_spread[MAX_LP];

static int read_topology(void) {
#ifdef _WIN32
    int lps[MAX_LP][4], nl[MAX_LP];
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    char *buf = (char *)malloc(len);
    if (buf == NULL ||
        !GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        free(buf);
        return 0;
    }
    n_cores = n_lp = 0;
    for (char *p = buf; p < buf + len;) {
        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)p;
        KAFFINITY mask = e->Processor.GroupMask[0].Mask;
        nl[n_cores] = 0;
        for (int b = 0; b < (int)(8 * sizeof(KAFFINITY)); b++)
            if ((mask >> b) & 1) {
                if (nl[n_cores] < 4) lps[n_cores][nl[n_cores]++] = b;
                core_of_lp[b] = n_cores;
                n_lp++;
            }
        n_cores++;
        p += e->Size;
    }
    free(buf);
    int t = 0;
    for (int s = 0; s < 4; s++)
        for (int c = 0; c < n_cores; c++)
            if (s < nl[c]) order_spread[t++] = lps[c][s];
    return 1;
#else
    return 0;
#endif
}

static int current_lp(void) {
#ifdef _WIN32
    return (int)GetCurrentProcessorNumber();
#else
    return -1;
#endif
}

static int pin_current_thread(int lp) {
#ifdef _WIN32
    return SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << lp) != 0;
#else
    (void)lp;
    return 0;
#endif
}

static int apply_affinity(const char *policy, int local_rank, int t) {
    if (strcmp(policy, "none") == 0) return 1;
    if (!read_topology()) return 0;
    if (t == 1) return pin_current_thread(order_spread[local_rank % n_lp]);
    int ok = 1;
#pragma omp parallel num_threads(t) reduction(&& : ok)
    ok = pin_current_thread(order_spread[(local_rank * t + omp_get_thread_num()) % n_lp]);
    return ok;
}

/* "lp;lp;..." of the threads of this rank, and the number of distinct physical cores. */
static void placement(int t, char *out, int *cores_used) {
    int lp[MAX_LP];
    int team = 1;
    if (t > 1) {
#pragma omp parallel num_threads(t)
        {
            volatile double x = 0.0;
            for (int r = 0; r < 2000000; r++) x += 1.0;
            (void)x;
            if (omp_get_thread_num() < MAX_LP) lp[omp_get_thread_num()] = current_lp();
            if (omp_get_thread_num() == 0) team = omp_get_num_threads();
        }
    } else {
        lp[0] = current_lp();
    }
    int pos = 0, used[MAX_LP] = {0}, nc = 0;
    out[0] = '\0';
    read_topology();
    for (int j = 0; j < team && j < MAX_LP; j++) {
        if (pos < PLACE_LEN - 8) pos += snprintf(out + pos, PLACE_LEN - pos, "%s%d", j ? ";" : "", lp[j]);
        if (lp[j] >= 0 && lp[j] < MAX_LP && !used[core_of_lp[lp[j]]]++) nc++;
    }
    *cores_used = nc;
}

/* ======================================================================
 * Distributed multiplication
 * ====================================================================== */
typedef struct {
    int n, bs, threads, barriers;
    MPI_Comm comm;
    int *counts, *displs; /* in elements (rows * n) */
    double *A_local;      /* m_r x n block of A (rank 0: points into A) */
    double *B;            /* n x n (rank 0: the input B) */
    int own_buffers;
} ctx_t;

typedef struct {
    double total, scatter, bcast, compute, gather, comp_min, comp_max, comp_self;
} times_t;

static int rows_of(int n, int p, int r) { return n / p + (r < n % p ? 1 : 0); }

/* Allocates the receive buffers (outside the timed region). On rank 0, A and B are the
 * inputs; on the other ranks they are ignored. Returns 0 on allocation failure. */
static int ctx_setup(ctx_t *c, int n, int bs, int threads, int barriers, const double *A,
                     const double *B) {
    c->n = n;
    c->bs = bs;
    c->threads = threads;
    c->barriers = barriers;
    c->comm = MPI_COMM_WORLD;
    c->counts = (int *)malloc(world_size * sizeof(int));
    c->displs = (int *)malloc(world_size * sizeof(int));
    int first = 0;
    for (int r = 0; r < world_size; r++) {
        c->counts[r] = rows_of(n, world_size, r) * n;
        c->displs[r] = first * n;
        first += rows_of(n, world_size, r);
    }
    if (world_rank == 0) {
        c->A_local = (double *)A;
        c->B = (double *)B;
        c->own_buffers = 0;
    } else {
        c->A_local = (double *)malloc((size_t)c->counts[world_rank] * sizeof(double) + 8);
        c->B = (double *)malloc((size_t)n * n * sizeof(double));
        c->own_buffers = 1;
    }
    int ok = c->counts && c->displs && c->A_local && c->B, all;
    MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_LAND, c->comm);
    return all;
}

static void ctx_free(ctx_t *c) {
    if (c->own_buffers) {
        free(c->A_local);
        free(c->B);
    }
    free(c->counts);
    free(c->displs);
}

static void phase_end(const ctx_t *c) {
    if (c->barriers) MPI_Barrier(c->comm);
}

/* One distributed multiplication. Returns the n x n product on rank 0 (NULL elsewhere);
 * *fail is set on every rank if any allocation failed. Times are those seen by rank 0. */
static double *run_once(ctx_t *c, times_t *tm, int *fail) {
    const int n = c->n, m = c->counts[world_rank] / (n > 0 ? n : 1);
    MPI_Barrier(c->comm);
    const double t0 = MPI_Wtime();
    if (world_rank == 0)
        MPI_Scatterv(c->A_local, c->counts, c->displs, MPI_DOUBLE, MPI_IN_PLACE, 0, MPI_DOUBLE, 0,
                     c->comm);
    else
        MPI_Scatterv(NULL, NULL, NULL, MPI_DOUBLE, c->A_local, c->counts[world_rank], MPI_DOUBLE,
                     0, c->comm);
    phase_end(c);
    const double t1 = MPI_Wtime();
    MPI_Bcast(c->B, n * n, MPI_DOUBLE, 0, c->comm);
    phase_end(c);
    const double t2 = MPI_Wtime();
    const double c0 = MPI_Wtime();
    double *C_local = c->threads > 1 ? mm_blocked_rows_omp(c->A_local, c->B, m, n, c->bs)
                                     : mm_blocked_rows(c->A_local, c->B, m, n, c->bs);
    const double c1 = MPI_Wtime();
    phase_end(c);
    const double t3 = MPI_Wtime();
    double *C = NULL;
    if (world_rank == 0) C = (double *)malloc((size_t)n * n * sizeof(double) + 8);
    int ok = C_local != NULL && (world_rank != 0 || C != NULL), all;
    MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_LAND, c->comm); /* failure check, rare path */
    if (!all) {
        *fail = 1;
        free(C_local);
        free(C);
        return NULL;
    }
    MPI_Gatherv(C_local, c->counts[world_rank], MPI_DOUBLE, C, c->counts, c->displs, MPI_DOUBLE,
                0, c->comm);
    MPI_Barrier(c->comm);
    const double t4 = MPI_Wtime();
    free(C_local);

    double comp = c1 - c0, cmin, cmax;
    MPI_Reduce(&comp, &cmin, 1, MPI_DOUBLE, MPI_MIN, 0, c->comm);
    MPI_Reduce(&comp, &cmax, 1, MPI_DOUBLE, MPI_MAX, 0, c->comm);
    tm->total = t4 - t0;
    tm->scatter = t1 - t0;
    tm->bcast = t2 - t1;
    tm->compute = t3 - t2;
    tm->gather = t4 - t3;
    tm->comp_min = cmin;
    tm->comp_max = cmax;
    tm->comp_self = comp;
    *fail = 0;
    return C;
}

/* ======================================================================
 * Self test (run with several rank counts): known answers and bitwise comparison with
 * the i-j-k kernel for sizes that are not multiples of the tile size or of the rank
 * count, including more ranks than rows (ranks with an empty block).
 * ====================================================================== */
static uint64_t lcg_state = 88172645463325252ULL;
static double lcg_uniform(void) { /* uniform in [-1, 1), deterministic */
    lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(lcg_state >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

/* Distributed product of root's A and B with the given settings; 1 on rank 0 if it is
 * bitwise equal to E (and the requested team size was used on every rank). */
static int dist_equals(const double *A, const double *B, const double *E, int n, int bs, int t,
                       int barriers) {
    ctx_t c;
    times_t tm;
    int fail = 0, ok = 0;
    omp_set_num_threads(t);
    if (!ctx_setup(&c, n, bs, t, barriers, A, B)) return 0;
    team_size_seen = 1;
    double *C = run_once(&c, &tm, &fail);
    /* A rank with an empty block still runs the parallel region (zero iterations). */
    int team = t > 1 ? team_size_seen : 1, team_min;
    MPI_Reduce(&team, &team_min, 1, MPI_INT, MPI_MIN, 0, c.comm);
    if (world_rank == 0)
        ok = !fail && memcmp(C, E, (size_t)n * n * sizeof(double)) == 0 &&
             (t == 1 || team_min == t);
    free(C);
    ctx_free(&c);
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return ok;
}

static int report(const char *name, int ok) {
    if (world_rank == 0) check(name, ok);
    return ok;
}

static int selftest(void) {
    int ok = 1;
    char name[128];
    const int threads[2] = {1, 3};
    omp_set_dynamic(0);
    for (int t = 0; t < 2; t++) {
        const int th = threads[t];
        double A3[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        double B3[9] = {9, 8, 7, 6, 5, 4, 3, 2, 1};
        double E3[9] = {30, 24, 18, 84, 69, 54, 138, 114, 90};
        snprintf(name, sizeof name, "P=%d t=%d: known 3x3 product", world_size, th);
        ok &= report(name, dist_equals(A3, B3, E3, 3, 2, th, 1));

        double A4[16], I4[16], Z4[16];
        for (int i = 0; i < 16; i++) {
            A4[i] = (double)(i * 3 - 7);
            I4[i] = (i % 5 == 0) ? 1.0 : 0.0;
            Z4[i] = 0.0;
        }
        snprintf(name, sizeof name, "P=%d t=%d: A * I == A, I * A == A, A * 0 == 0", world_size, th);
        ok &= report(name, dist_equals(A4, I4, A4, 4, 1, th, 1) &&
                               dist_equals(I4, A4, A4, 4, 1, th, 1) &&
                               dist_equals(A4, Z4, Z4, 4, 1, th, 1));

        double A2[4] = {1, 2, 0, 1}, B2[4] = {1, 0, 3, 1}, E2[4] = {7, 2, 3, 1};
        snprintf(name, sizeof name, "P=%d t=%d: non-commuting 2x2", world_size, th);
        ok &= report(name, dist_equals(A2, B2, E2, 2, 1, th, 1));
    }

    const int sizes[6] = {1, 7, 33, 100, 130, 257};
    const int blocks[3] = {DEFAULT_BLOCK, 16, 5};
    for (int s = 0; s < 6; s++) {
        const int n = sizes[s];
        double *A = (double *)malloc((size_t)n * n * sizeof(double));
        double *B = (double *)malloc((size_t)n * n * sizeof(double));
        for (int idx = 0; idx < n * n; idx++) A[idx] = lcg_uniform();
        for (int idx = 0; idx < n * n; idx++) B[idx] = lcg_uniform();
        double *R = mm_ijk(A, B, n); /* every rank generates the same data; root's is used */
        int all = 1;
        for (int t = 0; t < 2; t++)
            for (int b = 0; b < 3; b++)
                for (int bar = 0; bar < 2; bar++) {
                    int same = dist_equals(A, B, R, n, blocks[b], threads[t], bar);
                    if (!same && world_rank == 0)
                        printf("  mismatch: P=%d t=%d bs=%d barriers=%d n=%d\n", world_size,
                               threads[t], blocks[b], bar, n);
                    all &= same;
                }
        snprintf(name, sizeof name, "P=%d, t in {1,3}, bs in {64,16,5} == ijk, n=%d", world_size, n);
        ok &= report(name, all);
        free(R);
        free(A);
        free(B);
    }
    if (world_rank == 0) printf("selftest %s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}

/* ======================================================================
 * Benchmark
 * ====================================================================== */
static void memory_of_process(double *peak_ws, double *peak_private) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) {
        *peak_ws = (double)pmc.PeakWorkingSetSize;
        *peak_private = (double)pmc.PeakPagefileUsage;
        return;
    }
#endif
    *peak_ws = *peak_private = -1.0;
}

static int bench(int n, const char *path_a, const char *path_b, int t, const char *affinity,
                 int bs, int warmup, int reps, int barriers, const char *dump_path,
                 double init_s) {
    double *A = NULL, *B = NULL;
    int ok = 1, all;
    if (world_rank == 0) {
        A = read_dense(path_a, n);
        B = read_dense(path_b, n);
        ok = A != NULL && B != NULL;
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!ok) return 2;

    /* Ranks of the same node, for thread placement and oversubscription. */
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, world_rank, MPI_INFO_NULL, &node);
    int local_rank, local_size;
    MPI_Comm_rank(node, &local_rank);
    MPI_Comm_size(node, &local_size);
    omp_set_dynamic(0);
    omp_set_num_threads(t);
    ok = apply_affinity(affinity, local_rank, t);
    MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if (!all) {
        if (world_rank == 0) fprintf(stderr, "cannot apply affinity %s\n", affinity);
        return 5;
    }

    ctx_t c;
    if (!ctx_setup(&c, n, bs, t, barriers, A, B)) {
        if (world_rank == 0) fprintf(stderr, "allocation failed\n");
        return 3;
    }
    const char *mname = t > 1 ? "mpi_blocked_omp" : "mpi_blocked";
    if (world_rank == 0) {
        printf("# ranks,%d,threads_per_rank,%d,affinity,%s,block,%d,phase_barriers,%d\n",
               world_size, t, affinity, bs, barriers);
        printf("method,n,ranks,threads,phase,rep,total_s,scatter_s,bcast_s,compute_s,gather_s,"
               "compute_min_s,compute_max_s,checksum\n");
        fflush(stdout);
    }

    double *C = NULL;
    times_t tm;
    int fail = 0;
    double *comp_self = (double *)calloc(reps + 1, sizeof(double));
    for (int r = 0; r < warmup + reps; r++) {
        free(C);
        C = run_once(&c, &tm, &fail);
        if (fail) {
            if (world_rank == 0) fprintf(stderr, "allocation failed\n");
            return 3;
        }
        if (r >= warmup) comp_self[r - warmup] = tm.comp_self;
        if (world_rank == 0) {
            const int bar = c.barriers;
            printf("%s,%d,%d,%d,%s,%d,%.9e,", mname, n, world_size, t,
                   r < warmup ? "warmup" : "measure", r < warmup ? r : r - warmup, tm.total);
            if (bar)
                printf("%.9e,%.9e,%.9e,%.9e,", tm.scatter, tm.bcast, tm.compute, tm.gather);
            else
                printf(",,,,");
            printf("%.9e,%.9e,%.17g\n", tm.comp_min, tm.comp_max, checksum_dense(C, n));
            fflush(stdout);
        }
    }

    /* ---- per-rank information: host, memory, placement, compute times ---- */
    char host[HOST_LEN] = {0}, place[PLACE_LEN];
    int hlen, cores_used, team = t > 1 ? team_size_seen : 1;
    MPI_Get_processor_name(host, &hlen);
    host[HOST_LEN - 1] = '\0';
    placement(t, place, &cores_used);
    double mem[2];
    memory_of_process(&mem[0], &mem[1]);
    int info[5] = {local_rank, local_size, team, cores_used, n_lp};
    char *hosts = NULL, *places = NULL;
    double *mems = NULL, *comps = NULL;
    int *infos = NULL;
    if (world_rank == 0) {
        hosts = (char *)malloc((size_t)world_size * HOST_LEN);
        places = (char *)malloc((size_t)world_size * PLACE_LEN);
        mems = (double *)malloc((size_t)world_size * 2 * sizeof(double));
        comps = (double *)malloc((size_t)world_size * reps * sizeof(double));
        infos = (int *)malloc((size_t)world_size * 5 * sizeof(int));
    }
    MPI_Gather(host, HOST_LEN, MPI_CHAR, hosts, HOST_LEN, MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Gather(place, PLACE_LEN, MPI_CHAR, places, PLACE_LEN, MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Gather(mem, 2, MPI_DOUBLE, mems, 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(comp_self, reps, MPI_DOUBLE, comps, reps, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(info, 5, MPI_INT, infos, 5, MPI_INT, 0, MPI_COMM_WORLD);
    double init_max;
    MPI_Reduce(&init_s, &init_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (world_rank == 0) {
        /* Logical payload of each phase (bytes that must reach other ranks), split into
         * ranks on the same host as rank 0 and ranks on other hosts. */
        double sc_local = 0, sc_remote = 0, b_local = 0, b_remote = 0;
        int remote_hosts = 0, nodes = 1, team_ok = 1, oversub = 0;
        for (int r = 0; r < world_size; r++) {
            const char *h = hosts + (size_t)r * HOST_LEN;
            int same_as_root = strcmp(h, hosts) == 0, first_of_host = 1;
            for (int q = 0; q < r; q++)
                if (strcmp(h, hosts + (size_t)q * HOST_LEN) == 0) first_of_host = 0;
            if (first_of_host && r > 0) {
                nodes++;
                if (!same_as_root) remote_hosts++;
            }
            if (r > 0) {
                if (same_as_root) {
                    sc_local += 8.0 * c.counts[r];
                    b_local += 8.0 * n * n;
                } else {
                    sc_remote += 8.0 * c.counts[r];
                    b_remote += 8.0 * n * n;
                }
            }
            const int *in = infos + 5 * r;
            if (t > 1 && c.counts[r] > 0 && in[2] != t) team_ok = 0;
            if (in[1] * t > in[4]) oversub = 1;
        }
        printf("# nodes,%d,remote_hosts,%d,oversubscribed,%d,team_size_ok,%d\n", nodes,
               remote_hosts, oversub, team_ok);
        printf("# bytes_scatter_local,%.0f,bytes_scatter_remote,%.0f,bytes_bcast_local,%.0f,"
               "bytes_bcast_remote,%.0f,bytes_gather_local,%.0f,bytes_gather_remote,%.0f\n",
               sc_local, sc_remote, b_local, b_remote, sc_local, sc_remote);
        printf("# mpi_init_max_s,%.6f,wtick_s,%.3e\n", init_max, MPI_Wtick());
        printf("# hash_c,%016llx\n", (unsigned long long)hash_dense(C, n));
        printf("rank,host,local_rank,local_size,rows,team,distinct_cores,peak_working_set_bytes,"
               "peak_private_bytes,placement,compute_s_per_rep\n");
        for (int r = 0; r < world_size; r++) {
            const int *in = infos + 5 * r;
            printf("@rank,%d,%s,%d,%d,%d,%d,%d,%.0f,%.0f,%s,", r, hosts + (size_t)r * HOST_LEN,
                   in[0], in[1], c.counts[r] / n, in[2], in[3], mems[2 * r], mems[2 * r + 1],
                   places + (size_t)r * PLACE_LEN);
            for (int q = 0; q < reps; q++)
                printf("%s%.6e", q ? ";" : "", comps[(size_t)r * reps + q]);
            printf("\n");
        }
        fflush(stdout);
        if (dump_path != NULL && !write_dense(dump_path, C, n)) {
            fprintf(stderr, "cannot write %s\n", dump_path);
            return 4;
        }
    }
    free(C);
    free(comp_self);
    free(hosts);
    free(places);
    free(mems);
    free(comps);
    free(infos);
    ctx_free(&c);
    MPI_Comm_free(&node);
    free(A);
    free(B);
    return 0;
}

int main(int argc, char **argv) {
    const double i0 = now_seconds();
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    const double init_s = now_seconds() - i0;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    int rc = 1;
    if (argc >= 2 && strcmp(argv[1], "selftest") == 0) {
        rc = selftest();
    } else if (argc >= 2 && strcmp(argv[1], "bench") == 0) {
        int n = 0, warmup = 1, reps = 5, bs = DEFAULT_BLOCK, t = 1, barriers = 1;
        const char *path_a = NULL, *path_b = NULL, *dump = NULL, *affinity = "spread";
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--no-phase-barriers") == 0) { barriers = 0; continue; }
            if (i + 1 >= argc) break;
            if (strcmp(argv[i], "--n") == 0) n = atoi(argv[++i]);
            else if (strcmp(argv[i], "--a") == 0) path_a = argv[++i];
            else if (strcmp(argv[i], "--b") == 0) path_b = argv[++i];
            else if (strcmp(argv[i], "--threads") == 0) t = atoi(argv[++i]);
            else if (strcmp(argv[i], "--affinity") == 0) affinity = argv[++i];
            else if (strcmp(argv[i], "--block") == 0) bs = atoi(argv[++i]);
            else if (strcmp(argv[i], "--warmup") == 0) warmup = atoi(argv[++i]);
            else if (strcmp(argv[i], "--reps") == 0) reps = atoi(argv[++i]);
            else if (strcmp(argv[i], "--dump") == 0) dump = argv[++i];
        }
        if (n <= 0 || n > MAX_N || path_a == NULL || path_b == NULL || bs <= 0 || t <= 0 ||
            reps <= 0 || warmup < 0 || (strcmp(affinity, "none") && strcmp(affinity, "spread"))) {
            if (world_rank == 0) fprintf(stderr, "invalid arguments\n");
        } else {
            rc = bench(n, path_a, path_b, t, affinity, bs, warmup, reps, barriers, dump, init_s);
        }
    } else if (world_rank == 0) {
        fprintf(stderr, "usage: mpiexec -n P distributed selftest | bench --n N --a FILE --b FILE "
                        "[--threads T] [--affinity none|spread] [--block BS] [--warmup W] "
                        "[--reps R] [--no-phase-barriers] [--dump FILE]\n");
    }
    if (rc != 0 && rc != 1) MPI_Abort(MPI_COMM_WORLD, rc);
    MPI_Finalize();
    return rc;
}
