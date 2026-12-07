// GF(2) GPU elimination, device memory, and CUDA event timing
#include <cuda_runtime.h>
#include <string.h>
#include "gf2.h"

static void cuda_check(cudaError_t status, const char *call, int line)
{
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error at line %d (%s): %s\n", line, call, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) cuda_check((call), #call, __LINE__)

// Read these optional settings once, before warm-up and timed repetitions
// GF2_BLOCK_HANDLE_ROW=0 or false uses tiles; 1 or true uses one block per row
// GF2_TILE_WORDS and GF2_TILE_ROWS set the tiled block's x and y dimensions
// GF2_ROW_THREADS sets the one-row block's x dimension
// GF2_REDUCE_THREADS sets both pivot kernels' power-of-two block size
typedef struct {
    int block_handle_row;
    int tile_words;
    int tile_rows;
    int row_threads;
    int reduce_threads;
} LaunchConfig;

static int positive_setting(const char *name, int fallback)
{
    const char *value = getenv(name);
    char *end;
    long parsed;
    if (value == NULL) {
        if (fallback < 1) fail("Default launch dimensions must be positive.");
        return fallback;
    }
    errno = 0;
    parsed = strtol(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0' || parsed < 1 || parsed > INT_MAX) {
        fprintf(stderr, "%s must be a positive integer.\n", name);
        exit(EXIT_FAILURE);
    }
    return (int)parsed;
}

static const LaunchConfig *launch_config(void)
{
    static LaunchConfig config;
    static int initialized = 0;
    if (!initialized) {
        const char *mode = getenv("GF2_BLOCK_HANDLE_ROW");
        config.block_handle_row = 0;
        if (mode != NULL) {
            if (strcmp(mode, "1") == 0 || strcmp(mode, "true") == 0)
                config.block_handle_row = 1;
            else if (strcmp(mode, "0") != 0 && strcmp(mode, "false") != 0)
                fail("GF2_BLOCK_HANDLE_ROW must be 0, 1, false, or true.");
        }
        config.tile_words = positive_setting("GF2_TILE_WORDS", TILE_WORDS);
        config.tile_rows = positive_setting("GF2_TILE_ROWS", TILE_ROWS);
        config.row_threads = positive_setting("GF2_ROW_THREADS", REDUCE_THREADS);
        config.reduce_threads = positive_setting("GF2_REDUCE_THREADS", REDUCE_THREADS);
        if ((config.reduce_threads & (config.reduce_threads - 1)) != 0)
            fail("GF2_REDUCE_THREADS must be a power of two.");
        initialized = 1;
    }
    return &config;
}

static unsigned int ceil_div_positive(int value, int divisor)
{
    return (unsigned int)(value / divisor + (value % divisor != 0));
}

// Allocate four event boundaries per column and reuse them between repetitions
struct GpuProfile {
    int columns;
    cudaEvent_t *marks;
};

static void profile_mark(GpuProfile *profile, int column, int boundary)
{
    if (profile != NULL)
        CUDA_CHECK(cudaEventRecord(profile->marks[(size_t)column * 4 + boundary], 0));
}

// Each block searches blockDim.x rows and reduces their row indices
__global__ void find_pivot(const uint32_t *a, int m, int words, int column, const int *rank, int *partial)
{ 
    extern __shared__ int candidate[];              // Allocate one candidate per launched thread
    __shared__ int first_row;                       // Share the current rank(current pivot row) within this block
    int t = threadIdx.x;                     
    size_t row = blockIdx.x * blockDim.x + threadIdx.x; 
    int best = m;                                   // Use m as the sentinel for a missing pivot
    if (t == 0) first_row = *rank;                  // Read the current rank once per block
    __syncthreads();                                // Make the current rank visible to every thread
    if (row < m && row >= first_row) {              // Search only remaining valid rows
        int r = row; 
        uint32_t value = a[r * words + column / 32]; // Load the pivot word
        if ((value & (1u << (column % 32))) != 0u) best = r; // set pivot bit
    } 
    candidate[t] = best; // Store thread's candidate in shared memory (loading ends)
    __syncthreads(); 
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) { 
        if (t < stride && candidate[t + stride] < candidate[t]) {   // Compare a pair (reduction)
            candidate[t] = candidate[t + stride];                   // Keep the smaller row index
        } 
        __syncthreads(); // Finish this reduction level before the next one
    } 
    if (t == 0) partial[blockIdx.x] = candidate[0]; // Write one result per block
} 

// One block chooses the global pivot, swaps rows, and snapshots all XOR flags
__global__ void prepare_pivot(uint32_t *a, int m, int words, int column, const int *partial, int groups, int *rank, int *pivot, uint32_t *flags)
{ 
    extern __shared__ int candidate[];      // Allocate one reduction candidate per thread
    __shared__ int first_row;               // Destination row of a valid pivot
    __shared__ int selected_row;            // Chosen source row or the sentinel if none
    int t = threadIdx.x;
    int best = m;                           // Start with no valid pivot candidate
    if (t == 0) first_row = *rank;          // Read current rank (=pivot row)
    for (int j = t; j < groups; j += blockDim.x) { 
        int value = partial[j];             // Read one candidate from the previous kernel
        if (value < best) best = value;     // Keep this thread's smallest candidate
    } 
    candidate[t] = best; 
    __syncthreads(); 
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) { // 2nd reduction 
        if (t < stride && candidate[t + stride] < candidate[t]) { 
            candidate[t] = candidate[t + stride];   // Keep the smaller candidate
        } 
        __syncthreads();  // Complete this level before reading its results
    } 
    if (t == 0) {       // Single thread determinds the pivot
        selected_row = candidate[0];                    // Save the selected source row in shared memory
        *pivot = selected_row < m ? first_row : -1;     // Mark this column valid or skipped
        if (selected_row < m) *rank = first_row + 1;    // Count the newly accepted pivot
    } 
    __syncthreads();     // Make the decision visible before branching or swapping
    if (selected_row == m) return;                      // All threads skip a column with no pivot
    if (selected_row != first_row) {                    // Swap only when the pivot is in another row
        for (int w = t; w < words; w += blockDim.x) { 
            size_t dst = first_row * words + w; 
            size_t src = selected_row * words + w; 
            uint32_t temp = a[dst]; 
            a[dst] = a[src]; 
            a[src] = temp; 
        } 
    } 
    __syncthreads();    // Complete every swap before any thread reads an elimination flag
    // Set the elimination flag for stage 3
    for (size_t r = t; r < m; r += blockDim.x) { 
        uint32_t flag = 0u; 
        if (r != first_row) {  // Never eliminate the pivot row itself
            uint32_t value = a[r * words + column / 32];     
            flag = (value & (1u << (column % 32))) != 0u;    
        } 
        flags[r] = flag; 
    } 
} 

// One block updates blockDim.y rows by blockDim.x packed words
__global__ void eliminate_tiles(uint32_t *a, int m, int words, int column, const int *pivot, const uint32_t *flags)
{ 
    extern __shared__ uint32_t tile_shared[];  
    uint32_t *pivot_words = tile_shared;                // Reuse each pivot word across this block's rows
    uint32_t *row_flags = tile_shared + blockDim.x;     // Share each flag across this row's word threads
    __shared__ int pivot_row;                           // Share the pivot index within this block
    int x = threadIdx.x; 
    int y = threadIdx.y; 
    size_t r = blockIdx.y * blockDim.y + y; 
    size_t w = (column / 32) + blockIdx.x * blockDim.x + x;
    if (x == 0 && y == 0) pivot_row = *pivot;           // Read the pivot row index once per block
    __syncthreads();                                    // Make the pivot index visible before the branch
    if (pivot_row < 0) return;                          // Skip a column without a pivot
    if (y == 0) {   // First thread row load the pivot's word tile
        pivot_words[x] = w < words ? a[pivot_row * words + w] : 0u; // Pad the edge
    } 
    if (x == 0) row_flags[y] = r < m ? flags[r] : 0u;   // Load one flag per row in this tile
    __syncthreads();                                    // Publish all pivot words and flags before any XOR uses them
    if (r < m && w < words && row_flags[y] != 0u) {     // Update only valid words
        size_t index = r * words + w; 
        a[index] ^= pivot_words[x];                     // XOR 32 GF(2) elements with one packed operation
    } 
} 

// One block owns one complete target row; no shared memory or barrier is used
__global__ void eliminate_rows(uint32_t *a, int m, int words, int column, const int *pivot, const uint32_t *flags)
{ 
    int r = blockIdx.x; 
    int pivot_row = *pivot; 
    if (r >= m || pivot_row < 0) return;                // Skip an invalid row or a column without a pivot
    if (r == pivot_row || flags[r] == 0u) return;       
    size_t row_base = r * words;           
    size_t pivot_base = pivot_row * words; 
    for (int w = column / 32 + threadIdx.x; w < words; w += blockDim.x) { 
        a[row_base + w] ^= a[pivot_base + w];           // Update 32 elements using this thread's unique target word
    } 
} 

void workspace_create(Workspace *s, int m, int n)
{
    struct cudaDeviceProp prop;
    const LaunchConfig *config = launch_config();
    static int printed_config = 0;
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    s->m = m;
    s->n = n;
    s->words = words_for(n);
    s->groups = (int)ceil_div_positive(m, config->reduce_threads);
    s->bytes = matrix_bytes(m, n);
    if (s->groups > prop.maxGridSize[0] || config->reduce_threads > prop.maxThreadsPerBlock || config->reduce_threads > prop.maxThreadsDim[0] || (size_t)config->reduce_threads * sizeof(int) + 2 * sizeof(int) > prop.sharedMemPerBlock)
        fail("Pivot-reduction dimensions exceed this GPU's launch limits.");
    if (config->block_handle_row) {
        if (m > prop.maxGridSize[0] || config->row_threads > prop.maxThreadsPerBlock || config->row_threads > prop.maxThreadsDim[0])
            fail("One-row elimination dimensions exceed this GPU's launch limits.");
    } else {
        size_t tile_shared_bytes = ((size_t)config->tile_words + config->tile_rows) * sizeof(uint32_t);

        if ((long long)config->tile_words * config->tile_rows > prop.maxThreadsPerBlock ||
            config->tile_words > prop.maxThreadsDim[0] || config->tile_rows > prop.maxThreadsDim[1] ||
            ceil_div_positive(m, config->tile_rows) > (unsigned int)prop.maxGridSize[1] ||
            ceil_div_positive(s->words, config->tile_words) > (unsigned int)prop.maxGridSize[0] ||
            tile_shared_bytes + sizeof(int) > prop.sharedMemPerBlock)
            fail("Tiled elimination dimensions exceed this GPU's launch limits.");

    }
    if (!printed_config) {
        printf("Pivot blocks: (%d,1,1); block_handle_row=%s\n", config->reduce_threads, config->block_handle_row ? "true" : "false");
        if (config->block_handle_row)
            printf("Elimination kernel: eliminate_rows; block=(%d,1,1); grid=(m,1,1); shared memory=0 bytes\n", config->row_threads);
        else
            printf("Elimination kernel: eliminate_tiles; block=(%d,%d,1); tile=%d rows by %d words\n", config->tile_words, config->tile_rows, config->tile_rows, config->tile_words);
        printf("Stage 3 / eliminate_tiles_ms reports the selected elimination kernel in either mode.\n");
        printed_config = 1;
    }
    CUDA_CHECK(cudaMalloc((void **)&s->a, s->bytes));
    CUDA_CHECK(cudaMalloc((void **)&s->flags, (size_t)m * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc((void **)&s->partial, (size_t)s->groups * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&s->rank, sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&s->pivot, sizeof(int)));
}

void workspace_destroy(Workspace *s)
{
    CUDA_CHECK(cudaFree(s->pivot));
    CUDA_CHECK(cudaFree(s->rank));
    CUDA_CHECK(cudaFree(s->partial));
    CUDA_CHECK(cudaFree(s->flags));
    CUDA_CHECK(cudaFree(s->a));
}

void reset_input(Workspace *s, const uint32_t *input)
{
    CUDA_CHECK(cudaMemcpy(s->a, input, s->bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(s->rank, 0, sizeof(int)));
}

// Called by launch_elimination function which does not measure execution times
// Also called by launch_elimination_profiled which measures kernel execution times 
static void launch_elimination_impl(Workspace *s, GpuProfile *profile)
{ 
    const LaunchConfig *config = launch_config();       // Reuse settings loaded before timing begins
    size_t reduction_shared = (size_t)config->reduce_threads * sizeof(int); 
    size_t elimination_shared = 0; 
    dim3 block; 
    dim3 grid; 
    if (config->block_handle_row) { // Assign one entire row to each one-dimensional block (using bit packing only)
        block.x = (unsigned int)config->row_threads;    
        block.y = 1; 
        grid.x = (unsigned int)s->m;                    // Launch one block for each matrix row
        grid.y = 1; 
    } else {                        // Assign one rectangular row-and-word tile to each block (bit packing + pivot reuse)
        block.x = (unsigned int)config->tile_words;     
        block.y = (unsigned int)config->tile_rows;      
        grid.y = ceil_div_positive(s->m, config->tile_rows); 
        elimination_shared = ((size_t)config->tile_words + config->tile_rows) * sizeof(uint32_t);  // Reserve pivot words and flags
    } 
    block.z = 1; 
    grid.z = 1; 
    for (int c = 0; c < s->n; ++c) { 
        int suffix_words = s->words - c / 32; // Include the current packed word
        if (!config->block_handle_row) grid.x = ceil_div_positive(suffix_words, config->tile_words);   // Tile only the remaining words (from word containing j:pivot column ~ n)
        profile_mark(profile, c, 0);    // Record start
        find_pivot<<<s->groups, config->reduce_threads, reduction_shared>>>(s->a, s->m, s->words, c, s->rank, s->partial);                          
        CUDA_CHECK(cudaGetLastError()); 
        profile_mark(profile, c, 1);    // End stage 1 and start stage 2
        prepare_pivot<<<1, config->reduce_threads, reduction_shared>>>(s->a, s->m, s->words, c, s->partial, s->groups, s->rank, s->pivot, s->flags); // Swap and set elimination flag
        CUDA_CHECK(cudaGetLastError()); 
        profile_mark(profile, c, 2);    // End stage 2 and start stage 3
        if (config->block_handle_row) { 
            eliminate_rows<<<grid, block>>>(s->a, s->m, s->words, c, s->pivot, s->flags);                       // One block handles one row
        } else { 
            eliminate_tiles<<<grid, block, elimination_shared>>>(s->a, s->m, s->words, c, s->pivot, s->flags);  // Pivot reuse
        } 
        CUDA_CHECK(cudaGetLastError()); 
        profile_mark(profile, c, 3);    // End
    } 
} 

void launch_elimination(Workspace *s)
{
    launch_elimination_impl(s, NULL);
}

void launch_elimination_profiled(Workspace *s, GpuProfile *profile)
{
    if (profile == NULL || profile->columns != s->n)
        fail("Kernel profiler dimensions do not match the matrix.");
    launch_elimination_impl(s, profile);
}

GpuProfile *gpu_profile_create(int columns)
{
    GpuProfile *profile;
    size_t count;
    if (columns < 1 || (size_t)columns > SIZE_MAX / 4 / sizeof(cudaEvent_t))
        fail("Invalid kernel profiler size.");
    profile = (GpuProfile *)host_alloc(sizeof(GpuProfile));
    profile->columns = columns;
    count = (size_t)columns * 4;
    profile->marks = (cudaEvent_t *)host_alloc(count * sizeof(cudaEvent_t));
    // Event allocation stays outside the measured elimination interval
    for (size_t k = 0; k < count; ++k)
        CUDA_CHECK(cudaEventCreate(&profile->marks[k]));
    return profile;
}

void gpu_profile_collect(GpuProfile *profile, GpuKernelTimes *times)
{
    float elapsed;
    times->find_pivot_ms = 0.0;
    times->prepare_pivot_ms = 0.0;
    times->eliminate_tiles_ms = 0.0;
    // Wait once after all columns; never synchronize after individual kernels
    CUDA_CHECK(cudaEventSynchronize(profile->marks[(size_t)profile->columns * 4 - 1]));
    for (int c = 0; c < profile->columns; ++c) {
        cudaEvent_t *mark = profile->marks + (size_t)c * 4;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, mark[0], mark[1]));
        times->find_pivot_ms += elapsed;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, mark[1], mark[2]));
        times->prepare_pivot_ms += elapsed;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, mark[2], mark[3]));
        times->eliminate_tiles_ms += elapsed;
    }
}

void gpu_profile_destroy(GpuProfile *profile)
{
    if (profile == NULL) return;
    for (size_t k = 0; k < (size_t)profile->columns * 4; ++k)
        CUDA_CHECK(cudaEventDestroy(profile->marks[k]));
    free(profile->marks);
    free(profile);
}

int fetch_output(Workspace *s, uint32_t *output)
{
    int rank;
    CUDA_CHECK(cudaMemcpy(output, s->a, s->bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&rank, s->rank, sizeof(int), cudaMemcpyDeviceToHost));
    return rank;
}

// Keep CUDA runtime types out of the C-only test and generator files
struct GpuTimer {
    cudaEvent_t start, stop;
};

void gpu_print_device(void)
{
    struct cudaDeviceProp prop;
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    printf("GPU: %s; compute capability %d.%d\n", prop.name, prop.major, prop.minor);
}

void gpu_synchronize(void)
{
    CUDA_CHECK(cudaDeviceSynchronize());
}

GpuTimer *gpu_timer_create(void)
{
    GpuTimer *timer = (GpuTimer *)host_alloc(sizeof(GpuTimer));
    CUDA_CHECK(cudaEventCreate(&timer->start));
    CUDA_CHECK(cudaEventCreate(&timer->stop));
    return timer;
}

void gpu_timer_start(GpuTimer *timer)
{
    CUDA_CHECK(cudaEventRecord(timer->start, 0));
}

float gpu_timer_stop(GpuTimer *timer)
{
    float milliseconds;
    CUDA_CHECK(cudaEventRecord(timer->stop, 0));
    CUDA_CHECK(cudaEventSynchronize(timer->stop));
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, timer->start, timer->stop));
    return milliseconds;
}

void gpu_timer_destroy(GpuTimer *timer)
{
    CUDA_CHECK(cudaEventDestroy(timer->stop));
    CUDA_CHECK(cudaEventDestroy(timer->start));
    free(timer);
}
