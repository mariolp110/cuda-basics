# CUDA kernels from scratch: vector add, reduction and matrix multiplication

Hand-written CUDA C++ kernels, checked against the CPU and against cuBLAS, with the time of each version measured
on a GPU.

<!-- Fill in after running (day 5): GPU used, a results table and the charts in results/. -->

## What is inside

| Program | Kernels | What it shows |
|---|---|---|
| `src/vector_add.cu` | one thread per element | the cost of copying data between CPU and GPU |
| `src/reduction.cu` | shared-memory tree reduction, two versions | synchronisation and keeping threads busy |
| `src/matmul.cu` | naive and tiled (shared memory), compared with cuBLAS | memory reuse and coalesced access |

Every program checks its result before reporting a time.

## How to run

On a machine with an NVIDIA GPU and the CUDA toolkit (or in Google Colab with `colab.ipynb`):

```bash
nvcc -O3 -arch=native -o bin/matmul src/matmul.cu -lcublas && ./bin/matmul
```

## Results

<!-- table + results/*.png -->

## What I learned

<!-- In your own words: answers to the questions in PLANO.md. -->
