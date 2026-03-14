# Performance Tips

How to get the best performance out of numc.

## Build with `-march=native`

The biggest performance gain comes from building with native SIMD support. This is enabled by default (`NUMC_OPTIMIZE_NATIVE=ON`):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

This ensures numc uses AVX2, AVX-512, NEON, or SVE -- whatever your CPU supports. Without it, you get the scalar fallback, which can be 4-16x slower for SIMD-heavy operations.

## Use Contiguous Arrays

Operations on contiguous arrays take the **SIMD fast path**: flat loops with AVX2/NEON vectorization and OpenMP parallelism. Non-contiguous arrays (from transpose or slice) fall back to a generic N-dimensional walker.

```c
// Fast: contiguous arrays
NumcArray *a = numc_array_rand(ctx, shape, 2, NUMC_DTYPE_FLOAT32);
NumcArray *b = numc_array_rand(ctx, shape, 2, NUMC_DTYPE_FLOAT32);
numc_add(a, b, out);  // SIMD fast path

// Slower: transposed (non-contiguous) array
numc_array_transpose(a, (size_t[]){1, 0});
numc_add(a, b, out);  // Generic ND walker
```

If you need to do many operations on a transposed array, make it contiguous first:

```c
numc_array_transpose(a, axes);
numc_array_contiguous(a);  // One-time copy cost
// Now all subsequent operations use the fast path
```

## Use `float32` for Bulk Computation

`float32` processes **twice as many elements per SIMD register** as `float64`:

| Type | Elements per AVX2 Register | Relative Throughput |
|------|---------------------------|-------------------|
| `FLOAT32` | 8 | 2x |
| `FLOAT64` | 4 | 1x |
| `INT32` | 8 | 2x |
| `INT8` | 32 | 8x |

If you don't need double precision, prefer `FLOAT32`.

## Use Checkpoints in Loops

Without checkpoints, loop iterations that create temporary arrays cause unbounded memory growth:

```c
// Bad: memory grows every iteration
for (int i = 0; i < 10000; i++) {
  NumcArray *temp = numc_array_rand(ctx, shape, 2, NUMC_DTYPE_FLOAT32);
  // temp is never freed until numc_ctx_free()
}

// Good: reuse memory each iteration
NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
for (int i = 0; i < 10000; i++) {
  NumcArray *temp = numc_array_rand(ctx, shape, 2, NUMC_DTYPE_FLOAT32);
  // ... use temp ...
  numc_ctx_restore(ctx, cp);  // Reclaim temp's memory
}
```

## Use In-Place Operations When Possible

In-place operations avoid allocating an output array:

```c
// Allocates output
numc_mul_scalar(a, 2.0, out);

// Modifies a directly -- no output allocation needed
numc_mul_scalar_inplace(a, 2.0);
```

Available in-place operations: `numc_add_scalar_inplace`, `numc_sub_scalar_inplace`, `numc_mul_scalar_inplace`, `numc_div_scalar_inplace`, `numc_neg_inplace`, `numc_abs_inplace`, `numc_exp_inplace`, `numc_log_inplace`, `numc_sqrt_inplace`, `numc_clip_inplace`.

## Matmul Performance

### Use `numc_matmul`, Not `numc_matmul_naive`

`numc_matmul` automatically selects the optimal implementation:
- **Small matrices**: GEMMSUP (unpacked SIMD, avoids packing overhead)
- **Large matrices**: packed GEMM with cache blocking and micro-kernels

`numc_matmul_naive` is a simple triple-loop for correctness validation only.

### Square-ish Matrices Are Fastest

The packed GEMM kernel is optimized for matrices that are roughly square or have balanced dimensions. Very tall-and-skinny or short-and-wide matrices may not fully utilize the cache blocking strategy.

## Batch Processing: Multiple Contexts

For batch processing where each item is independent, use separate contexts:

```c
void process_batch(const float *items[], size_t n) {
  for (size_t i = 0; i < n; i++) {
    NumcCtx *ctx = numc_ctx_create();

    // Process item i with its own context
    // ... create arrays, compute ...

    numc_ctx_free(ctx);  // Instant cleanup, no fragmentation
  }
}
```

This keeps memory usage constant regardless of batch size.

## OpenMP Thread Count

numc uses all available cores by default. Control thread count with the `OMP_NUM_THREADS` environment variable:

```bash
OMP_NUM_THREADS=4 ./my_program
```

For small-to-medium arrays (< 512 KB of data), numc skips threading entirely and uses SIMD-only, since thread overhead would negate any gains.
