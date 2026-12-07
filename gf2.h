// Shared packed-matrix types, small host helpers, and C-callable interfaces
#ifndef GF2_H
#define GF2_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <errno.h>

#define REDUCE_THREADS 256
#define TILE_WORDS 32
#define TILE_ROWS 8

typedef struct {
    int m, n, words, groups;
    size_t bytes;
    uint32_t *a, *flags;
    int *partial, *rank, *pivot;
} Workspace;

typedef struct GpuTimer GpuTimer;
typedef struct GpuProfile GpuProfile;

// Each value sums one kernel's CUDA-event intervals over every matrix column
typedef struct {
    double find_pivot_ms;
    double prepare_pivot_ms;
    double eliminate_tiles_ms;
} GpuKernelTimes;

static inline void fail(const char *message)
{
    fprintf(stderr, "ERROR: %s\n", message);
    exit(EXIT_FAILURE);
}

static inline int words_for(int n)
{
    return n / 32 + (n % 32 != 0);
}

static inline size_t matrix_bytes(int m, int n)
{
    size_t words = (size_t)words_for(n);
    if ((size_t)m > SIZE_MAX / sizeof(uint32_t) / words)
        fail("Matrix allocation size overflows size_t.");
    return (size_t)m * words * sizeof(uint32_t);
}

static inline void *host_alloc(size_t bytes)
{
    void *p = calloc(1, bytes);
    if (p == NULL) fail("Host allocation failed.");
    return p;
}

static inline int bit_at(const uint32_t *a, int words, int r, int c)
{
    return (int)((a[(size_t)r * words + c / 32] >> (c % 32)) & 1u);
}

static inline int positive_integer(const char *text, int allow_zero)
{
    char *end;
    long value;
    errno = 0;
    value = strtol(text, &end, 10);
    if (errno || end == text || *end != '\0' || value < (allow_zero ? 0 : 1) || value > INT_MAX - REDUCE_THREADS)
        fail("Invalid integer argument or matrix dimension.");
    return (int)value;
}

static inline void write_matrix(FILE *f, const uint32_t *a, int m, int n)
{
    int words = words_for(n);
    size_t row_bytes = (size_t)n * 2;
    char *line = (char *)host_alloc(row_bytes);
    fprintf(f, "%d %d\n", m, n);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            line[(size_t)c * 2] = (char)('0' + bit_at(a, words, r, c));
            line[(size_t)c * 2 + 1] = c + 1 == n ? '\n' : ' ';
        }
        if (fwrite(line, 1, row_bytes, f) != row_bytes)
            fail("Error while writing matrix output.");
    }
    free(line);
    if (ferror(f)) fail("Error while writing matrix output.");
}

// Use C linkage when these declarations are included by the CUDA compiler
#ifdef __cplusplus
extern "C" {
#endif

// GPU workspace, elimination, result transfer, and CUDA event timing
void workspace_create(Workspace *s, int m, int n);
void workspace_destroy(Workspace *s);
void reset_input(Workspace *s, const uint32_t *input);
void launch_elimination(Workspace *s);
void launch_elimination_profiled(Workspace *s, GpuProfile *profile);
GpuProfile *gpu_profile_create(int columns);
void gpu_profile_collect(GpuProfile *profile, GpuKernelTimes *times);
void gpu_profile_destroy(GpuProfile *profile);
int fetch_output(Workspace *s, uint32_t *output);
void gpu_print_device(void);
void gpu_synchronize(void);
GpuTimer *gpu_timer_create(void);
void gpu_timer_start(GpuTimer *timer);
float gpu_timer_stop(GpuTimer *timer);
void gpu_timer_destroy(GpuTimer *timer);

// Random input generation from a known RREF
void make_known_case(uint32_t *input, uint32_t *expected,
                     int m, int n, int rank, uint32_t seed);
void generate_file(int argc, char **argv);

#ifdef __cplusplus
}
#endif

#endif
