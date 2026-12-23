# Get Started

## Prerequisites

- **CMake** 3.25 or higher
- **C23 compiler**: GCC 14+, Clang 19+, or `clang-cl` on Windows. MSVC projects can include and link numc, but `cl.exe` cannot compile numc itself
- **OpenMP** (optional but recommended for parallelism)

## Build from Source

```bash
git clone https://github.com/rizukirr/numc.git
cd numc
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
sudo cmake --install build
```

### Build Options

| Option | Default | Description |
|--------|---------|-------------|
| `NUMC_ENABLE_ASAN` | OFF | Enable AddressSanitizer for debugging |
| `NUMC_WERROR` | OFF | Treat compiler warnings as errors |
| `NUMC_OPTIMIZE_NATIVE` | ON | Use `-march=native` for best SIMD on your hardware |
| `NUMC_BUILD_TESTS` | ON (standalone) | Build the test suite |
| `NUMC_BUILD_BENCHMARKS` | OFF | Build benchmark suite |

### Using the Helper Script

The project includes `run.sh` for common workflows:

```bash
./run.sh debug       # Debug build with ASan, runs demos
./run.sh release     # Optimized Release build
./run.sh test        # Debug build, runs all tests
./run.sh bench       # Release build, runs the benchmark suite
./run.sh check       # CI simulation: format + lint + test
./run.sh clean       # Remove all build directories
```

### Cross-Compilation

numc supports cross-compiling for ARM and RISC-V with QEMU emulation:

```bash
./run.sh neon test   # AArch64 NEON
./run.sh sve test    # AArch64 SVE
./run.sh rvv test    # RISC-V RVV
./run.sh avx512 test # x86 AVX-512 (via QEMU)
```

## Your First Program

Create `main.c`:

```c
#include <numc/numc.h>
#include <stdio.h>

int main() {
  // Step 1: Create a context (owns all arrays)
  NumcCtx *ctx = numc_ctx_create();
  if (!ctx) {
    fprintf(stderr, "Failed to create context\n");
    return 1;
  }

  // Step 2: Create arrays
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);
  float data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  numc_array_write(a, data);

  // Step 3: Perform operations
  NumcArray *out = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);
  numc_mul_scalar(a, 2.0, out);  // out = a * 2

  printf("a:\n");
  numc_array_print(a);
  printf("a * 2:\n");
  numc_array_print(out);

  // Step 4: Inspect properties
  printf("ndim: %zu, size: %zu, dtype: float32\n",
         numc_array_ndim(out), numc_array_size(out));

  // Step 5: Free everything
  numc_ctx_free(ctx);
  return 0;
}
```

### Compile and Run

If numc is installed system-wide:

```bash
gcc main.c -lnumc -o demo
./demo
```

With pkg-config:

```bash
gcc main.c $(pkg-config --cflags --libs numc) -o demo
./demo
```

See [Building and Linking](Building-and-Linking) for CMake integration.

## Key Concepts

Before going deeper, here are the three things to understand:

1. **Contexts own arrays.** Every array belongs to a `NumcCtx`. When you free the context, all its arrays are freed in O(1). No per-array `free()` needed.

2. **You manage the output.** Most operations take an output array as a parameter. You create the output array with the right shape/dtype, then pass it to the operation.

3. **All types are supported.** Every operation works on all 10 numeric types. Scalar values (like `numc_add_scalar`) are automatically cast to the array's dtype.

## Next Steps

- [Context and Lifecycle](Context-Lifecycle) -- Understand arena memory management
- [Array Creation](Array-Creation) -- All the ways to create arrays
- [Math Operations](Math-Operations) -- Available operations with examples
