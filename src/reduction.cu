// Sum of all elements of a large vector (reduction).
// Each block reduces its part to one partial sum; the CPU adds the partial sums at the end.
#include <chrono>
#include <cmath>
#include "common.cuh"

constexpr int THREADS = 256;  // threads per block (a power of two)

// Version 1: each thread loads one element into shared memory, then the block adds them in pairs (tree reduction).
__global__ void reduce_v1(const float* in, float* partial, int n) {
    extern __shared__ float s[];
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    s[threadIdx.x] = (i<n) ? in[i] : 0;
    __syncthreads();

    for (int stride = blockDim.x / 2 ; stride > 0; stride /= 2){
        if (threadIdx.x < stride)
          s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}

// Version 2: each thread adds two elements while loading, so half the blocks are launched
// and no thread sits idle in the first step.
__global__ void reduce_v2(const float* in, float* partial, int n) {
    extern __shared__ float s[];
    int i = blockIdx.x * blockDim.x * 2 + threadIdx.x;  // first of this thread's two elements
    float x = (i < n) ? in[i] : 0;
    if (i + blockDim.x < n) x += in[i + blockDim.x];    // add the second one, if it exists
    s[threadIdx.x] = x;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride)
            s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}

template <typename Kernel>
float run(Kernel k, const float* din, float* dpartial, int n, int blocks, int reps, std::vector<float>& partial) {
    size_t shared = THREADS * sizeof(float);
    k<<<blocks, THREADS, shared>>>(din, dpartial, n);  // warm-up
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    GpuTimer t;
    t.start();
    for (int r = 0; r < reps; ++r) k<<<blocks, THREADS, shared>>>(din, dpartial, n);
    CUDA_CHECK_LAUNCH();
    float ms = t.stop() / reps;
    partial.assign(blocks, 0.f);
    CUDA_CHECK(cudaMemcpy(partial.data(), dpartial, blocks * sizeof(float), cudaMemcpyDeviceToHost));
    return ms;
}

int main() {
    print_gpu_name();
    const int sizes[] = {1 << 16, 1 << 20, 1 << 24};
    const int reps = 20;
    std::printf("CSV,kernel,n,cpu_ms,gpu_ms,gb_per_s,ok\n");

    for (int n : sizes) {
        auto v = random_vector(n);
        auto t0 = std::chrono::high_resolution_clock::now();
        double ref = 0.0;
        for (float x : v) ref += x;
        double cpu_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::high_resolution_clock::now() - t0).count();

        float *din, *dpartial;
        int blocks1 = (n + THREADS - 1) / THREADS;
        int blocks2 = (n + 2 * THREADS - 1) / (2 * THREADS);
        CUDA_CHECK(cudaMalloc(&din, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dpartial, blocks1 * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(din, v.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        struct { const char* name; float ms; std::vector<float> partial; } res[2];
        res[0].name = "reduce_v1";
        res[0].ms = run(reduce_v1, din, dpartial, n, blocks1, reps, res[0].partial);
        res[1].name = "reduce_v2";
        res[1].ms = run(reduce_v2, din, dpartial, n, blocks2, reps, res[1].partial);

        for (auto& r : res) {
            double sum = 0.0;
            for (float p : r.partial) sum += p;
            bool ok = std::fabs(sum - ref) <= 1e-3 * std::fmax(1.0, std::fabs(ref));
            double gbs = n * sizeof(float) / (r.ms * 1e6);  // bytes read / time
            std::printf("n=%9d  %-9s CPU %8.3f ms | GPU %8.4f ms (%6.1f GB/s) | %s\n",
                        n, r.name, cpu_ms, r.ms, gbs, ok ? "OK" : "FAILED");
            std::printf("CSV,%s,%d,%.4f,%.5f,%.2f,%d\n", r.name, n, cpu_ms, r.ms, gbs, ok);
        }
        cudaFree(din); cudaFree(dpartial);
    }
    return 0;
}
