// Day 4: square matrix multiplication C = A * B (n x n, row-major, float).
// Compares a naive kernel, a tiled kernel (shared memory) and cuBLAS, NVIDIA's library.
#include <chrono>
#include <cmath>
#include <cublas_v2.h>
#include "common.cuh"

constexpr int TILE = 16;  // the block is TILE x TILE threads

// TODO (day 4), naive version: each thread computes one element C[row][col].
//   row = blockIdx.y * blockDim.y + threadIdx.y;  col = blockIdx.x * blockDim.x + threadIdx.x;
//   if (row < n && col < n): sum over k of A[row * n + k] * B[k * n + col], then write C[row * n + col].
__global__ void matmul_naive(const float* A, const float* B, float* C, int n) {
    // write your code here
}

// TODO (day 4), tiled version: the block loads a TILE x TILE piece of A and of B into shared memory,
// every thread uses those pieces, and the block moves to the next piece (n / TILE steps, rounded up).
//   __shared__ float As[TILE][TILE], Bs[TILE][TILE];
//   for each tile t: load As[ty][tx] = A[row][t*TILE + tx] and Bs[ty][tx] = B[t*TILE + ty][col] (0 outside the matrix)
//                    __syncthreads(); add the TILE products; __syncthreads();
//   At the end, if row < n && col < n, write C[row * n + col].
__global__ void matmul_tiled(const float* A, const float* B, float* C, int n) {
    // write your code here
}

template <typename Kernel>
float time_kernel(Kernel k, const float* A, const float* B, float* C, int n, int reps) {
    dim3 block(TILE, TILE), grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    k<<<grid, block>>>(A, B, C, n);  // warm-up
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    GpuTimer t;
    t.start();
    for (int r = 0; r < reps; ++r) k<<<grid, block>>>(A, B, C, n);
    CUDA_CHECK_LAUNCH();
    return t.stop() / reps;
}

bool close_to(const std::vector<float>& x, const std::vector<float>& ref) {
    for (size_t i = 0; i < x.size(); ++i)
        if (std::fabs(x[i] - ref[i]) > 1e-3f * std::fmax(1.f, std::fabs(ref[i]))) return false;
    return true;
}

int main() {
    print_gpu_name();
    const int sizes[] = {256, 512, 1024, 2048};
    const int reps = 10;
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cuBLAS failed\n"); return 1; }
    std::printf("CSV,kernel,n,ms,gflops,ok\n");

    for (int n : sizes) {
        size_t elems = (size_t)n * n, bytes = elems * sizeof(float);
        auto A = random_vector(elems, 1), B = random_vector(elems, 2);
        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, bytes));
        CUDA_CHECK(cudaMalloc(&dB, bytes));
        CUDA_CHECK(cudaMalloc(&dC, bytes));
        CUDA_CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));
        double flops = 2.0 * n * n * n;

        // cuBLAS works in column-major order; computing B*A in column-major gives A*B in row-major.
        const float one = 1.f, zero = 0.f;
        auto gemm = [&] { cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dB, n, dA, n, &zero, dC, n); };
        gemm();
        CUDA_CHECK(cudaDeviceSynchronize());
        GpuTimer t;
        t.start();
        for (int r = 0; r < reps; ++r) gemm();
        float ms_cublas = t.stop() / reps;
        std::vector<float> ref(elems);
        CUDA_CHECK(cudaMemcpy(ref.data(), dC, bytes, cudaMemcpyDeviceToHost));

        if (n <= 512) {  // the CPU version is slow, so it only runs on the small sizes
            std::vector<float> cpu(elems, 0.f);
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < n; ++i)
                for (int k = 0; k < n; ++k) {
                    float a = A[i * n + k];
                    for (int j = 0; j < n; ++j) cpu[i * n + j] += a * B[k * n + j];
                }
            double cpu_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::high_resolution_clock::now() - t0).count();
            bool ok = close_to(ref, cpu);
            std::printf("n=%5d  cpu       %9.3f ms %8.1f GFLOP/s | %s\n", n, cpu_ms, flops / (cpu_ms * 1e6), ok ? "OK" : "FAILED");
            std::printf("CSV,cpu,%d,%.4f,%.2f,%d\n", n, cpu_ms, flops / (cpu_ms * 1e6), ok);
        }

        struct { const char* name; float ms; bool ok; } res[2];
        std::vector<float> out(elems);
        CUDA_CHECK(cudaMemset(dC, 0, bytes));
        res[0] = {"naive", time_kernel(matmul_naive, dA, dB, dC, n, reps), false};
        CUDA_CHECK(cudaMemcpy(out.data(), dC, bytes, cudaMemcpyDeviceToHost));
        res[0].ok = close_to(out, ref);
        CUDA_CHECK(cudaMemset(dC, 0, bytes));
        res[1] = {"tiled", time_kernel(matmul_tiled, dA, dB, dC, n, reps), false};
        CUDA_CHECK(cudaMemcpy(out.data(), dC, bytes, cudaMemcpyDeviceToHost));
        res[1].ok = close_to(out, ref);

        for (auto& r : res) {
            std::printf("n=%5d  %-9s %9.3f ms %8.1f GFLOP/s | %s\n", n, r.name, r.ms, flops / (r.ms * 1e6), r.ok ? "OK" : "FAILED");
            std::printf("CSV,%s,%d,%.4f,%.2f,%d\n", r.name, n, r.ms, flops / (r.ms * 1e6), r.ok);
        }
        std::printf("n=%5d  cublas    %9.3f ms %8.1f GFLOP/s | reference\n", n, ms_cublas, flops / (ms_cublas * 1e6));
        std::printf("CSV,cublas,%d,%.4f,%.2f,1\n", n, ms_cublas, flops / (ms_cublas * 1e6));
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }
    cublasDestroy(handle);
    return 0;
}
