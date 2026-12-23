# CUDA basics: vector addition, reduction and matrix multiplication

A learning project: small CUDA C++ kernels, checked for correctness and timed on an NVIDIA Tesla T4 (Google Colab).

| Program | Kernels | What it shows |
|---|---|---|
| `src/vector_add.cu` | one thread per element | the cost of copying data between CPU and GPU |
| `src/reduction.cu` | tree reduction in shared memory, two versions | synchronisation and keeping threads busy |
| `src/matmul.cu` | naive and tiled, compared with cuBLAS | reusing data through shared memory |

Results are compared with a CPU version (or with cuBLAS, for the matrices) and every program prints `OK` or `FAILED`.

## Results

The CPU versions are simple single-threaded loops, so they are a baseline and not the best a CPU can do.

### Vector addition, 16.8 million elements

| | Time |
|---|---|
| CPU | 16.5 ms |
| GPU, kernel only | 0.77 ms |
| GPU, kernel and copies | 43.9 ms |

The kernel is about 21 times faster than the CPU loop, but with the copies the GPU is slower overall.

![Vector addition](results/vector_add.png)

### Reduction, 16.8 million elements

| | Time | Data read |
|---|---|---|
| CPU | 48.8 ms | |
| `reduce_v1` | 0.87 ms | 77 GB/s |
| `reduce_v2` | 0.46 ms | 147 GB/s |

In `reduce_v2` each thread adds two elements while loading, so half as many blocks are needed. It is 1.9 times faster
than `reduce_v1`. The GPU times cover the kernel only: the copy to the GPU and the final sum of the partial results on
the CPU are not included.

![Reduction](results/reduction.png)

### Matrix multiplication, 2048 x 2048

| | Time | GFLOP/s |
|---|---|---|
| naive | 38.4 ms | 448 |
| tiled | 24.5 ms | 700 |
| cuBLAS | 2.6 ms | 6649 |

The tiled kernel is 1.6 times faster than the naive one. cuBLAS, NVIDIA's own library, is still about 9.5 times faster
than the tiled kernel.

![Matrix multiplication](results/matmul.png)

## What I learned

- A fast kernel is not enough: for a simple sum, copying the data takes longer than the computation.
- Threads in a block must wait for each other. My first reduction had `__syncthreads;` instead of `__syncthreads();`,
  so nothing was called, some threads read old values and the sum was wrong. It still compiled.
- When many threads need the same numbers, it pays to bring them once from global memory to shared memory and reuse them.

## How to run

In Google Colab, open `colab.ipynb`, choose a T4 GPU and run all the cells. On a machine with an NVIDIA GPU and the
CUDA toolkit:

```bash
mkdir -p bin results
nvcc -O3 -arch=native -o bin/vector_add src/vector_add.cu && ./bin/vector_add | tee results/vector_add.txt
nvcc -O3 -arch=native -o bin/reduction src/reduction.cu && ./bin/reduction | tee results/reduction.txt
nvcc -O3 -arch=native -o bin/matmul src/matmul.cu -lcublas && ./bin/matmul | tee results/matmul.txt
python bench/plot.py
```
