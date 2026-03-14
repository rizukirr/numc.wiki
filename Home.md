# Welcome to numc

**numc** is a high-performance N-dimensional tensor library engineered in pure **C23**. It is designed for scientific computing, machine learning, and high-frequency data processing, prioritizing raw throughput, cache efficiency, and deterministic memory management.

## Key Features

- **C23 Foundation**: Leverages the latest C standard for enhanced type safety and modern language features.
- **Arena-Based Memory Management**: Uses a high-concurrency arena allocator (`NumcCtx`) for O(1) tensor lifecycle management and zero fragmentation.
- **SIMD-First Dispatch System**: Support for AVX2, AVX-512, NEON, SVE/SVE2, and RVV with scalar fallbacks.
- **Hardware-Aware Optimization**: Extensive use of SIMD intrinsics, alignment hints, and prefetching.
- **Zero-Copy Geometry**: Metadata-only manipulations for reshapes, transposes, and slicing.
- **OpenMP Parallelization**: Multi-accumulator kernels for high-bandwidth operations.

## Documentation Sections

1. [Context and Lifecycle](Context-Lifecycle) - Managing memory with `NumcCtx`.
2. [Array Creation and Properties](Array-Creation) - Creating and inspecting `NumcArray`.
3. [Mathematical Operations](Math-Operations) - Arithmetic, reductions, and matrix multiplication.
4. [Random and Weight Initialization](Random-Initialization) - PRNG and weight initialization (He, Xavier).
5. [Error Handling](Error-Handling) - Working with `NumcErrorCode` and error reporting.
6. [Data Types](Data-Types) - Supported `NumcDType` and type group macros.

## Quick Start

```c
#include <numc/numc.h>
#include <stdio.h>

int main() {
  NumcCtx *ctx = numc_ctx_create();

  size_t shape[] = {3, 3};
  NumcArray *a = numc_array_zeros(ctx, shape, 2, NUMC_DTYPE_FLOAT32);
  NumcArray *b = numc_array_fill(ctx, shape, 2, NUMC_DTYPE_FLOAT32, &(float){2.0f});

  NumcArray *out = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32);
  numc_add(a, b, out);

  numc_array_print(out);

  numc_ctx_free(ctx);
  return 0;
}
```
