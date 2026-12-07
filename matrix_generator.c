// Random GF(2) input generation with a known RREF and rank
#include "gf2.h"
#include <string.h>

// The generator starts from a known RREF and applies invertible row operations
// It generates test inputs; it never solves an input matrix on the CPU
static uint32_t random_word(uint32_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

void make_known_case(uint32_t *input, uint32_t *expected, int m, int n, int rank, uint32_t seed)
{
    int words = words_for(n);
    int *pivots = (int *)host_alloc((size_t)n * sizeof(int));
    uint32_t state = seed == 0 ? 1u : seed;
    for (int r = 0; r < rank; ++r) pivots[(int)((long long)r * n / rank)] = 1;
    for (int r = 0; r < rank; ++r) {
        int lead = (int)((long long)r * n / rank);
        expected[(size_t)r * words + lead / 32] |= 1u << (lead % 32);
        for (int c = lead + 1; c < n; ++c)
            if (!pivots[c] && (random_word(&state) & 1u))
                expected[(size_t)r * words + c / 32] |= 1u << (c % 32);
    }
    memcpy(input, expected, matrix_bytes(m, n));
    if (m > 1) {
        for (long long step = 0; step < 8LL * m + 32; ++step) {
            int dst = (int)(random_word(&state) % (uint32_t)m);
            int src = (int)(random_word(&state) % (uint32_t)m);
            int swap = (int)(random_word(&state) & 1u);
            if (dst == src) continue;
            for (int w = 0; w < words; ++w) {
                size_t d = (size_t)dst * words + w, s = (size_t)src * words + w;
                if (swap) {
                    uint32_t temp = input[d]; input[d] = input[s]; input[s] = temp;
                } else input[d] ^= input[s];
            }
        }
    }
    free(pivots);
}

void generate_file(int argc, char **argv)
{
    int m, n, rank, seed;
    uint32_t *input, *expected;
    FILE *f;
    if (argc != 7) fail("Usage: --generate m n rank seed output.txt");
    m = positive_integer(argv[2], 0);
    n = positive_integer(argv[3], 0);
    rank = positive_integer(argv[4], 1);
    seed = positive_integer(argv[5], 0);
    if (rank > m || rank > n) fail("Generated rank exceeds min(m,n).");
    input = (uint32_t *)host_alloc(matrix_bytes(m, n));
    expected = (uint32_t *)host_alloc(matrix_bytes(m, n));
    make_known_case(input, expected, m, n, rank, (uint32_t)seed);
    f = fopen(argv[6], "w");
    if (f == NULL) fail("Cannot create generated matrix file.");
    write_matrix(f, input, m, n);
    fprintf(f, "EXPECTED %d\n", rank);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c)
            fprintf(f, "%d%c", bit_at(expected, words_for(n), r, c), c + 1 == n ? '\n' : ' ');
    }
    if (ferror(f) || fclose(f) != 0) fail("Failed to finish generated matrix file.");
    free(expected);
    free(input);
    printf("Generated %s: %dx%d, known rank %d.\n", argv[6], m, n, rank);
}

// Build this standalone generator with -DGF2_GENERATOR_MAIN
#ifdef GF2_GENERATOR_MAIN
#include <inttypes.h>
#include <sys/stat.h>

static char *join_path(const char *parent, const char *child)
{
    size_t size = strlen(parent) + strlen(child) + 2;
    char *path = (char *)host_alloc(size);
    snprintf(path, size, "%s/%s", parent, child);
    return path;
}

static void mkdir_one(const char *path)
{
    struct stat st;
    if (mkdir(path, 0777) == 0) return;
    if (errno == EEXIST && stat(path, &st) == 0 && S_ISDIR(st.st_mode)) return;
    fprintf(stderr, "Cannot create directory: %s\n", path);
    fail("Dataset directory creation failed.");
}

static void mkdir_parents(const char *path)
{
    char *copy = (char *)host_alloc(strlen(path) + 1);
    strcpy(copy, path);
    if (copy[0] == '\0') fail("Dataset directory must not be empty.");
    for (char *p = copy + 1; *p != '\0'; ++p) {
        if (*p == '/') {
            *p = '\0';
            mkdir_one(copy);
            *p = '/';
        }
    }
    mkdir_one(copy);
    free(copy);
}

static void save_plain_matrix(const char *path, const uint32_t *a, int m, int n)
{
    FILE *f = fopen(path, "w");
    if (f == NULL) {
        fprintf(stderr, "Cannot open output: %s\n", path);
        fail("Cannot create matrix file.");
    }
    write_matrix(f, a, m, n);
    if (fclose(f) != 0) fail("Failed to finish matrix file.");
}

static void save_pair(const char *root, const char *category, const char *name, const uint32_t *input, const uint32_t *answer, int m, int n)
{
    char relative[320];
    char *path;
    snprintf(relative, sizeof(relative), "inputs/%s/%s", category, name);
    path = join_path(root, relative);
    save_plain_matrix(path, input, m, n);
    free(path);
    snprintf(relative, sizeof(relative), "answers/%s/%s", category, name);
    path = join_path(root, relative);
    save_plain_matrix(path, answer, m, n);
    free(path);
}

// Add more reversible mixing for dense, seeded random test inputs
// These matrices have a prescribed rank; entries are not independent Bernoulli draws
static void make_random_case(uint32_t *input, uint32_t *answer, int m, int n, int rank, uint32_t seed)
{
    int words = words_for(n);
    uint32_t state = seed ^ UINT32_C(0x9e3779b9);
    if (state == 0) state = 1;
    make_known_case(input, answer, m, n, rank, seed);
    if (m < 2) return;
    for (long long step = 0; step < 32LL * m + 64; ++step) {
        int dst = (int)(random_word(&state) % (uint32_t)m);
        int src = (int)(random_word(&state) % (uint32_t)m);
        if (dst == src) continue;
        for (int w = 0; w < words; ++w)
            input[(size_t)dst * words + w] ^= input[(size_t)src * words + w];
    }
}

// Construct a full-rank RREF directly, with pivots in columns 0 through k-1
static void make_full_rank_answer(uint32_t *answer, int m, int n, uint32_t seed)
{
    int k = m < n ? m : n;
    int words = words_for(n);
    uint32_t state = seed == 0 ? 1u : seed;
    for (int r = 0; r < k; ++r) {
        answer[(size_t)r * words + r / 32] |= 1u << (r % 32);
        for (int c = k; c < n; ++c)
            if (random_word(&state) & 1u)
                answer[(size_t)r * words + c / 32] |= 1u << (c % 32);
    }
}

// Undo a prescribed sequence of invertible row operations on a known answer
// A lazy common XOR vector avoids an O(m*n*k) generation loop
// This constructs an input only
static void make_worst_case(uint32_t *input, uint32_t *answer, int m, int n, uint32_t seed, int maximize_swaps)
{
    int k = m < n ? m : n;
    int words = words_for(n);
    uint32_t *common = (uint32_t *)host_alloc((size_t)words * sizeof(uint32_t));
    make_full_rank_answer(answer, m, n, seed);
    memcpy(input, answer, matrix_bytes(m, n));
    for (int pivot = k - 1; pivot >= 0; --pivot) {
        int do_swap = maximize_swaps && pivot + 1 < m;
        for (int w = 0; w < words; ++w) {
            size_t here = (size_t)pivot * words + w;
            uint32_t old_here = input[here];
            uint32_t pivot_word = old_here ^ common[w];
            if (do_swap) {
                size_t next = (size_t)(pivot + 1) * words + w;
                uint32_t old_next = input[next];
                input[here] = old_next ^ pivot_word;
                input[next] = old_here ^ pivot_word;
            } else {
                input[here] = old_here ^ pivot_word;
            }
            common[w] ^= pivot_word;
        }
    }
    for (int r = 0; r < m; ++r)
        for (int w = 0; w < words; ++w)
            input[(size_t)r * words + w] ^= common[w];
    free(common);
}

static void add_count(uint64_t *sum, uint64_t value)
{
    if (UINT64_MAX - *sum < value) fail("Operation count exceeds uint64_t.");
    *sum += value;
}

static void generate_suite(int argc, char **argv)
{
    const char *root;
    const char *directories[] = {"inputs/random", "inputs/worst", "answers/random", "answers/worst"};
    int m, n, count, rank, k, words;
    uint32_t seed;
    char name[256], manifest_name[256];
    char *path;
    FILE *manifest;
    size_t bytes;
    if (argc < 6 || argc > 7) {
        printf("Usage: %s DATASET_DIR M N RANDOM_CASES SEED [RANDOM_RANK]\n", argv[0]);
        printf("Creates separate inputs/random, inputs/worst, answers/random, answers/worst folders.\n");
        exit(argc == 2 && strcmp(argv[1], "--help") == 0 ? EXIT_SUCCESS : EXIT_FAILURE);
    }
    root = argv[1];
    m = positive_integer(argv[2], 0);
    n = positive_integer(argv[3], 0);
    count = positive_integer(argv[4], 1);
    seed = (uint32_t)positive_integer(argv[5], 0);
    k = m < n ? m : n;
    rank = argc == 7 ? positive_integer(argv[6], 1) : k;
    if (rank > k) fail("Random-case rank exceeds min(m,n).");
    if (count > 10000) fail("Use at most 10000 random cases per generator call.");
    words = words_for(n);
    bytes = matrix_bytes(m, n);
    mkdir_parents(root);
    for (size_t i = 0; i < sizeof(directories) / sizeof(directories[0]); ++i) {
        path = join_path(root, directories[i]);
        mkdir_parents(path);
        free(path);
    }
    snprintf(manifest_name, sizeof(manifest_name), "manifest_m%d_n%d_r%d_s%" PRIu32 ".tsv", m, n, rank, seed);
    path = join_path(root, manifest_name);
    manifest = fopen(path, "w");
    free(path);
    if (manifest == NULL) fail("Cannot create dataset manifest.");
    fprintf(manifest, "case\tkind\tm\tn\trank\tseed\texpected_swaps\texpected_row_adds\texpected_xor32\n");
    for (int i = 0; i < count; ++i) {
        uint32_t case_seed = seed + (uint32_t)i;
        uint32_t *input = (uint32_t *)host_alloc(bytes);
        uint32_t *answer = (uint32_t *)host_alloc(bytes);
        make_random_case(input, answer, m, n, rank, case_seed);
        snprintf(name, sizeof(name), "random_m%d_n%d_r%d_s%" PRIu32 "_%03d.txt", m, n, rank, seed, i + 1);
        save_pair(root, "random", name, input, answer, m, n);
        fprintf(manifest, "random/%s\trandom_known_rank\t%d\t%d\t%d\t%" PRIu32 "\t-\t-\t-\n",
                name, m, n, rank, case_seed);
        printf("Generated random/%s and its exact RREF.\n", name);
        free(answer);
        free(input);
    }
    for (int mode = 0; mode < 2; ++mode) {
        int maximize_swaps = mode == 0;
        const char *kind = maximize_swaps ? "swapmax" : "xormax";
        uint64_t swaps = 0, adds = 0, xor32 = 0;
        uint32_t *input = (uint32_t *)host_alloc(bytes);
        uint32_t *answer = (uint32_t *)host_alloc(bytes);
        make_worst_case(input, answer, m, n, seed, maximize_swaps);
        for (int pivot = 0; pivot < k; ++pivot) {
            int do_swap = maximize_swaps && pivot + 1 < m;
            uint64_t active = (uint64_t)(m - 1 - do_swap);
            add_count(&swaps, (uint64_t)do_swap);
            add_count(&adds, active);
            add_count(&xor32, active * (uint64_t)(words - pivot / 32));
        }
        snprintf(name, sizeof(name), "%s_m%d_n%d_s%" PRIu32 ".txt", kind, m, n, seed);
        save_pair(root, "worst", name, input, answer, m, n);
        fprintf(manifest, "worst/%s\t%s\t%d\t%d\t%d\t%" PRIu32 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\n",
                name, kind, m, n, k, seed, swaps, adds, xor32);
        printf("Generated worst/%s: predicted swaps=%" PRIu64 ", row_adds=%" PRIu64 ", XOR32=%" PRIu64 ".\n",
               name, swaps, adds, xor32);
        free(answer);
        free(input);
    }
    if (ferror(manifest) || fclose(manifest) != 0) fail("Failed to finish dataset manifest.");
    printf("Saved %d input/answer pairs under %s. No elimination was executed.\n", count + 2, root);
}

int main(int argc, char **argv)
{
    generate_suite(argc, argv);
    return EXIT_SUCCESS;
}
#endif
