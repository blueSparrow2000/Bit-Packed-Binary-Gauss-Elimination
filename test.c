// C host main, matrix input/output, result checks, and the existing self-tests
#include "gf2.h"
#include <string.h>

// This validator checks structure only; it does not perform row elimination
static int rref_rank(const uint32_t *a, int m, int n)
{
    int words = words_for(n), rank = 0, previous = -1, saw_zero = 0;
    for (int r = 0; r < m; ++r) {
        int lead = -1;
        if (n % 32 != 0 && (a[(size_t)r * words + words - 1] >> (n % 32)) != 0u)
            return -1;
        for (int c = 0; c < n; ++c) {
            if (bit_at(a, words, r, c)) { lead = c; break; }
        }
        if (lead < 0) { saw_zero = 1; continue; }
        if (saw_zero || lead <= previous) return -1;
        for (int other = 0; other < m; ++other)
            if (other != r && bit_at(a, words, other, lead)) return -1;
        previous = lead;
        ++rank;
    }
    return rank;
}

static void token(FILE *f, char *buffer)
{
    if (fscanf(f, "%127s", buffer) != 1) fail("Unexpected end of matrix file.");
}


// [Bit packing function] Reads .txt matrix file's 0,1 and performs bit-packing and store them in input matrix 'a'
static void read_bits(FILE *f, uint32_t *a, int m, int n)
{
    char buffer[128];
    int words = words_for(n);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            token(f, buffer);
            if (strcmp(buffer, "1") == 0)
                a[(size_t)r * words + c / 32] |= 1u << (c % 32);
            else if (strcmp(buffer, "0") != 0)
                fail("Every matrix entry must be exactly 0 or 1.");
        }
    }
}

// The original code packs the input matrix once per program run and keeps it in host RAM
// Each iteration copies that same array to the GPU
static uint32_t *read_input(const char *path, int *m, int *n, uint32_t **expected, int *expected_rank)
{
    FILE *f = fopen(path, "r");
    char buffer[128];
    uint32_t *input;
    if (f == NULL) fail("Cannot open input matrix file.");
    token(f, buffer); *m = positive_integer(buffer, 0);     // save matrix row size
    token(f, buffer); *n = positive_integer(buffer, 0);     // save matrix column size
    input = (uint32_t *)host_alloc(matrix_bytes(*m, *n));   // allocate input matrix in host RAM
    read_bits(f, input, *m, *n);                            // fill the bitipacked matrix 'input'
    *expected = NULL;
    *expected_rank = -1;
    if (fscanf(f, "%127s", buffer) == 1) {
        if (strcmp(buffer, "EXPECTED") != 0) fail("Extra input must begin with EXPECTED.");
        token(f, buffer);
        *expected_rank = positive_integer(buffer, 1);
        if (*expected_rank > *m || *expected_rank > *n) fail("Invalid expected rank.");
        *expected = (uint32_t *)host_alloc(matrix_bytes(*m, *n));
        read_bits(f, *expected, *m, *n);
        if (rref_rank(*expected, *m, *n) != *expected_rank) fail("EXPECTED is not a valid RREF.");
        if (fscanf(f, "%127s", buffer) == 1) fail("Unexpected extra tokens in matrix file.");
    }
    if (ferror(f)) fail("Error while reading input matrix file.");
    fclose(f);
    return input;
}

// Read an independently generated RREF file without solving the input on the CPU
static uint32_t *read_answer(const char *path, int m, int n, int *rank)
{
    int answer_m, answer_n, unused_rank;
    uint32_t *nested = NULL;
    uint32_t *answer = read_input(path, &answer_m, &answer_n, &nested, &unused_rank);
    if (nested != NULL) fail("Answer files must contain only dimensions and RREF entries.");
    if (answer_m != m || answer_n != n) fail("Input and answer dimensions do not match.");
    *rank = rref_rank(answer, m, n);
    if (*rank < 0) fail("The answer file is not in RREF.");
    return answer;
}

static void compare_answer(const uint32_t *output, const uint32_t *answer, int m, int n, int rank, int expected_rank)
{
    int words = words_for(n);
    if (rank == expected_rank && memcmp(output, answer, matrix_bytes(m, n)) == 0) return;
    fprintf(stderr, "FAIL: expected rank=%d, GPU rank=%d\n", expected_rank, rank);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            int actual = bit_at(output, words, r, c);
            int expected = bit_at(answer, words, r, c);
            if (actual != expected) {
                fprintf(stderr, "First mismatch (zero-based): row=%d col=%d expected=%d actual=%d\n", r, c, expected, actual);
                fail("GPU output differs from the expected RREF.");
            }
        }
    }
    fail("GPU rank or packed padding differs from the expected result.");
}

static int compare_float(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static int compare_stage_time(const void *left, const void *right)
{
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

// A sample is one kernel's cumulative event time over all matrix columns
static double stage_median(double *samples, int repeats)
{
    qsort(samples, (size_t)repeats, sizeof(double), compare_stage_time);
    return 0.5 * (samples[(repeats - 1) / 2] + samples[repeats / 2]);
}

static void check_gpu_case(const uint32_t *input, const uint32_t *expected, int m, int n, int expected_rank, int case_id)
{
    Workspace s;
    int rank;
    uint32_t *output = (uint32_t *)host_alloc(matrix_bytes(m, n));
    workspace_create(&s, m, n);
    reset_input(&s, input);
    launch_elimination(&s);
    rank = fetch_output(&s, output);
    if (rank != expected_rank || rref_rank(output, m, n) != expected_rank || memcmp(output, expected, s.bytes) != 0) {
        fprintf(stderr, "FAIL case=%d shape=%dx%d expected_rank=%d actual_rank=%d\n", case_id, m, n, expected_rank, rank);
        exit(EXIT_FAILURE);
    }
    workspace_destroy(&s);
    free(output);
}

// Encode the entire span of three three-bit rows without Gaussian elimination
static int small_span(const uint32_t rows[3])
{
    int span = 0;
    for (int subset = 0; subset < 8; ++subset) {
        unsigned int value = 0;
        for (int r = 0; r < 3; ++r) if (subset & (1 << r)) value ^= rows[r];
        span |= 1 << value;
    }
    return span;
}

static void self_test(void)
{
    uint32_t oracle[256][3];
    int oracle_rank[256], count = 0;
    const int shapes[][2] = {
        {1,1}, {1,33}, {3,1}, {3,5}, {5,3}, {7,31}, {8,32}, {9,33},
        {9,65}, {31,63}, {32,64}, {33,65}, {255,33}, {256,65},
        {257,67}, {513,129}, {9,1023}, {9,1024}, {9,1025}, {17,1057}, {65537,1}
    };
    for (int i = 0; i < 256; ++i) oracle_rank[i] = -1;
    for (int bits = 0; bits < 512; ++bits) {
        uint32_t rows[3] = {(uint32_t)(bits & 7), (uint32_t)((bits >> 3) & 7), (uint32_t)((bits >> 6) & 7)};
        int rank = rref_rank(rows, 3, 3);
        if (rank >= 0) {
            int key = small_span(rows);
            if (oracle_rank[key] >= 0) fail("Duplicate RREF in exhaustive oracle.");
            memcpy(oracle[key], rows, sizeof(rows));
            oracle_rank[key] = rank;
        }
    }
    for (int bits = 0; bits < 512; ++bits) {
        uint32_t rows[3] = {(uint32_t)(bits & 7), (uint32_t)((bits >> 3) & 7), (uint32_t)((bits >> 6) & 7)};
        int key = small_span(rows);
        if (oracle_rank[key] < 0) fail("Missing RREF in exhaustive oracle.");
        check_gpu_case(rows, oracle[key], 3, 3, oracle_rank[key], ++count);
    }
    printf("PASS: all 512 binary 3x3 inputs (independent row-space enumeration).\n");
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i) {
        int m = shapes[i][0], n = shapes[i][1], k = m < n ? m : n;
        int ranks[4] = {0, 1, k / 2, k};
        for (int j = 0; j < 4; ++j) {
            int duplicate = 0;
            for (int q = 0; q < j; ++q) if (ranks[q] == ranks[j]) duplicate = 1;
            if (duplicate) continue;
            uint32_t *input = (uint32_t *)host_alloc(matrix_bytes(m, n));
            uint32_t *expected = (uint32_t *)host_alloc(matrix_bytes(m, n));
            make_known_case(input, expected, m, n, ranks[j], (uint32_t)(12345 + count));
            if (rref_rank(expected, m, n) != ranks[j]) fail("Test generator produced invalid RREF.");
            check_gpu_case(input, expected, m, n, ranks[j], ++count);
            free(expected);
            free(input);
        }
    }
    printf("PASS: %d total GPU cases, exact packed output and rank.\n", count);
}

int main(int argc, char **argv)
{
    Workspace s;
    GpuTimer *timer;
    GpuProfile *profile;
    GpuKernelTimes kernel_times;
    double *stage_samples, stage_medians[3];
    uint32_t *input, *output, *expected;
    int m, n, rank = 0, expected_rank, repeats = 7;
    int separate_answer = argc >= 2 && strcmp(argv[1], "--case") == 0;
    const char *input_path = NULL, *answer_path = NULL, *output_path = NULL;
    float *times, median;
    if (sizeof(uint32_t) != 4 || sizeof(int) != 4) fail("This program requires 32-bit words and ints.");
    if (argc >= 2 && strcmp(argv[1], "--generate") == 0) {
        generate_file(argc, argv);
        return EXIT_SUCCESS;
    }
    if (argc < 2 || (separate_answer ? (argc != 5 && argc != 6) : argc > 4) || strcmp(argv[1], "--help") == 0) {
        printf("Usage:\n  %s input.txt [output.txt] [repeats]\n"
               "  %s --case input.txt answer.txt output.txt [repeats]\n"
               "  %s --self-test\n  %s --generate m n rank seed output.txt\n", argv[0], argv[0], argv[0], argv[0]);
        return argc >= 2 && strcmp(argv[1], "--help") == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    gpu_print_device();
    if (strcmp(argv[1], "--self-test") == 0) {
        if (argc != 2) fail("--self-test takes no additional arguments.");
        self_test();
        return EXIT_SUCCESS;
    }
    if (separate_answer) {
        input_path = argv[2];
        answer_path = argv[3];
        output_path = argv[4];
        if (argc == 6) repeats = positive_integer(argv[5], 0);
    } else {
        input_path = argv[1];
        if (argc >= 3) output_path = argv[2];
        if (argc == 4) repeats = positive_integer(argv[3], 0);
    }
    if (repeats > 10000) fail("Use at most 10000 timing repetitions.");
    input = read_input(input_path, &m, &n, &expected, &expected_rank);         // Given Input matrix is bit-packed once and saved in the host RAM throught each trials! So you only have to do it once  
    if (separate_answer) {
        if (expected != NULL) fail("--case input must not contain an inline EXPECTED section.");
        expected = read_answer(answer_path, m, n, &expected_rank);
        printf("Answer file: %s\n", answer_path);
    }
    output = (uint32_t *)host_alloc(matrix_bytes(m, n));
    times = (float *)host_alloc((size_t)repeats * sizeof(float));
    stage_samples = (double *)host_alloc((size_t)repeats * 3 * sizeof(double));
    workspace_create(&s, m, n);
    timer = gpu_timer_create();
    profile = gpu_profile_create(n);
    printf("Stage 1: find_pivot\n");
    printf("Stage 2: prepare_pivot (final pivot selection, swap, rank, and flags)\n");
    printf("Stage 3: eliminate_tiles\n");
    reset_input(&s, input);
    launch_elimination(&s);
    gpu_synchronize();
    for (int trial = 0; trial < repeats; ++trial) {
        reset_input(&s, input);
        gpu_timer_start(timer);
        launch_elimination_profiled(&s, profile);
        times[trial] = gpu_timer_stop(timer);
        // Collect completed event intervals outside the total GPU timer
        gpu_profile_collect(profile, &kernel_times);
        stage_samples[trial] = kernel_times.find_pivot_ms;
        stage_samples[(size_t)repeats + trial] = kernel_times.prepare_pivot_ms;
        stage_samples[(size_t)repeats * 2 + trial] = kernel_times.eliminate_tiles_ms;
        rank = fetch_output(&s, output);
        if (rref_rank(output, m, n) != rank) fail("RREF structure or reported rank is invalid.");
        if (expected != NULL) compare_answer(output, expected, m, n, rank, expected_rank);
        printf("Trial %d: %.6f ms\n", trial + 1, times[trial]);
        printf("Stage trial %d: total=%.6f ms; stage1=%.6f ms; stage2=%.6f ms; stage3=%.6f ms\n", trial + 1, times[trial], kernel_times.find_pivot_ms, kernel_times.prepare_pivot_ms, kernel_times.eliminate_tiles_ms);
    }
    qsort(times, (size_t)repeats, sizeof(float), compare_float);
    median = repeats % 2 ? times[repeats / 2] : 0.5f * (times[repeats / 2 - 1] + times[repeats / 2]);
    printf("Shape: %dx%d; packed row: %d words; rank: %d\n", m, n, s.words, rank);
    printf("CUDA-event elimination time: median=%.6f ms; min=%.6f ms; runs=%d\n", median, times[0], repeats);
    printf("Timing includes all 3*n launches and device idle gaps; excludes transfers and validation.\n");
    for (int stage = 0; stage < 3; ++stage)
        stage_medians[stage] = stage_median(stage_samples + (size_t)stage * repeats, repeats);
    printf("Stage medians: stage1=%.6f ms; stage2=%.6f ms; stage3=%.6f ms\n", stage_medians[0], stage_medians[1], stage_medians[2]);
    printf("Stage times sum all n columns per run; warm-up is excluded.\n");
    printf("CUDA events add timing overhead; intervals can include device idle gaps. Independent medians need not add up.\n");
    printf("STAGE_MEDIANS_MS\t%.6f\t%.6f\t%.6f\n", stage_medians[0], stage_medians[1], stage_medians[2]);
    if (expected != NULL) printf("PASS: exact EXPECTED matrix and rank, on every timed run.\n");
    else printf("PASS: RREF structure only; input/output row equivalence was not independently checked.\n");
    if (separate_answer)
        printf("CASE_METRICS\t%d\t%d\t%d\t%d\t%.6f\t%.6f\n", m, n, rank, repeats, median, times[0]);
    if (output_path != NULL) {
        FILE *f = fopen(output_path, "w");
        if (f == NULL) fail("Cannot create output matrix file.");
        write_matrix(f, output, m, n);
        if (fclose(f) != 0) fail("Failed to finish output matrix file.");
        printf("Wrote %s\n", output_path);
    } else if (m <= 16 && n <= 64) {
        printf("RREF (dimensions followed by rows):\n");
        write_matrix(stdout, output, m, n);
    }
    gpu_profile_destroy(profile);
    gpu_timer_destroy(timer);
    workspace_destroy(&s);
    free(stage_samples);
    free(times);
    free(expected);
    free(output);
    free(input);
    return EXIT_SUCCESS;
}
