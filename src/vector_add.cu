// Day 1-2: vector addition c = a + b.
// Measures the CPU version and, on the GPU, the copies (host->device, device->host) and the kernel separately.
#include <chrono>
#include <cmath>
#include "common.cuh"

// TODO (day 1): each thread adds one element.
//   1. Compute the global index i from blockIdx.x, blockDim.x and threadIdx.x.
//   2. If i < n, write c[i] = a[i] + b[i]  (the check matters: the last block may have extra threads).
__global__ void vector_add(const float* a, const float* b, float* c, int n) {
    // write your code here
}

int main() {
    print_gpu_name();
    const int sizes[] = {1 << 10, 1 << 14, 1 << 18, 1 << 22, 1 << 24};
    const int threads = 256;
    std::printf("CSV,kernel,n,cpu_ms,h2d_ms,kernel_ms,d2h_ms,ok\n");

    for (int n : sizes) {
        auto a = random_vector(n, 1), b = random_vector(n, 2);
        std::vector<float> c_cpu(n), c_gpu(n, 0.f);

        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < n; ++i) c_cpu[i] = a[i] + b[i];
        double cpu_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::high_resolution_clock::now() - t0).count();

        float *da, *db, *dc;
        size_t bytes = n * sizeof(float);
        CUDA_CHECK(cudaMalloc(&da, bytes));
        CUDA_CHECK(cudaMalloc(&db, bytes));
        CUDA_CHECK(cudaMalloc(&dc, bytes));

        GpuTimer t;
        t.start();
        CUDA_CHECK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
        float h2d = t.stop();

        int blocks = (n + threads - 1) / threads;
        vector_add<<<blocks, threads>>>(da, db, dc, n);  // warm-up (first launch is slower)
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaDeviceSynchronize());
        t.start();
        vector_add<<<blocks, threads>>>(da, db, dc, n);
        CUDA_CHECK_LAUNCH();
        float kern = t.stop();

        t.start();
        CUDA_CHECK(cudaMemcpy(c_gpu.data(), dc, bytes, cudaMemcpyDeviceToHost));
        float d2h = t.stop();

        bool ok = true;
        for (int i = 0; i < n && ok; ++i) ok = std::fabs(c_cpu[i] - c_gpu[i]) < 1e-5f;

        std::printf("n=%9d  CPU %8.3f ms | GPU: copies in %7.3f ms, kernel %7.3f ms, copy out %7.3f ms | %s\n",
                    n, cpu_ms, h2d, kern, d2h, ok ? "OK" : "FAILED");
        std::printf("CSV,vector_add,%d,%.4f,%.4f,%.4f,%.4f,%d\n", n, cpu_ms, h2d, kern, d2h, ok);

        cudaFree(da); cudaFree(db); cudaFree(dc);
    }
    return 0;
}
