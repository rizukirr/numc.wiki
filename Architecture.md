# Architecture Overview

This page explains how numc works under the hood. Understanding the internals helps you write faster code and debug unexpected behavior.

## Arena Allocator

Every `NumcCtx` owns a bump-pointer arena. The arena is organized as a linked list of memory blocks:

```
NumcCtx
  └─ Arena
       ├─ Block 1 (4 KB) ── [Array1][Array2][data...]
       ├─ Block 2 (8 KB) ── [Array3][data...]
       └─ Block 3 (16 KB) ── [large data...]
```

- **Allocation** is a pointer bump: increment the block's write position by the requested size. O(1), no free-list search.
- **Growth**: blocks double in size (4 KB -> 8 KB -> 16 KB). Very large allocations get their own block.
- **Alignment**: all allocations are aligned using bitmask padding: `padding = (-ptr) & (alignment - 1)`.
- **Free**: `numc_ctx_free()` walks the block list and frees all blocks. Individual arrays cannot be freed.
- **Checkpoints**: save/restore the block write position to reclaim temporary allocations.

## NumcArray Structure

```
NumcArray
  ├─ ctx          → owning context
  ├─ data         → 32-byte aligned buffer (NUMC_SIMD_ALIGN)
  ├─ shape        → points to _shape_buf (inline) or heap
  ├─ strides      → points to _strides_buf (inline) or heap
  ├─ _shape_buf[8]    (inline storage for dims <= 8)
  ├─ _strides_buf[8]  (inline storage for dims <= 8)
  ├─ dim          → number of dimensions
  ├─ elem_size    → bytes per element
  ├─ size         → total element count
  ├─ capacity     → allocated elements
  ├─ is_contiguous → cached flag
  └─ dtype        → NumcDType enum
```

Key design choices:
- **Inline shape/strides**: for arrays with <= 8 dimensions (the common case), shape and stride arrays are stored inline in the struct, avoiding a separate allocation.
- **32-byte alignment**: data pointers are aligned to 32 bytes for AVX2 loads/stores. This is the `NUMC_SIMD_ALIGN` constant.
- **Contiguity flag**: cached on creation and updated by reshape/transpose, enabling fast-path detection without recomputing.

## Three-Layer Operation Dispatch

All operations follow the same three-layer structure:

```
┌─────────────────────────────────────────────────────┐
│  Public API (include/numc/math.h)                   │
│  numc_add(), numc_matmul(), numc_sum(), ...         │
│  → validates inputs, allocates output               │
├─────────────────────────────────────────────────────┤
│  Dispatcher (src/*/dispatch.h)                      │
│  → contiguous fast-path (flat SIMD loop)            │
│  → OR non-contiguous (recursive ND walk)            │
├─────────────────────────────────────────────────────┤
│  Kernels (src/*/kernel.h, src/intrinsics/*.h)       │
│  → per-type code via X-macros                       │
│  → ISA-specific SIMD intrinsics                     │
└─────────────────────────────────────────────────────┘
```

### Example: `numc_add(a, b, out)`

1. **Public API**: validates that `a`, `b`, `out` are non-NULL, same dtype, compatible shapes.
2. **Dispatcher**: checks if all arrays are contiguous and same-shape.
   - **Yes**: calls the SIMD fast-path kernel (e.g., `_fast_add_f32_avx2()`) with OMP chunking.
   - **No**: falls back to `_binary_op()`, which walks the ND shape recursively.
3. **Kernel**: the SIMD kernel processes 8 floats at a time (AVX2), with a scalar tail loop.

## SIMD Architecture

### Compile-Time ISA Detection

`src/arch_dispatch.h` defines macros based on compiler-provided feature flags:

| Macro | Detects | Register Width |
|-------|---------|---------------|
| `NUMC_HAVE_AVX512` | AVX-512F + AVX-512BW | 512 bits |
| `NUMC_HAVE_AVX2` | AVX2 + FMA | 256 bits |
| `NUMC_HAVE_SVE2` | ARM SVE2 | Scalable |
| `NUMC_HAVE_SVE` | ARM SVE | Scalable |
| `NUMC_HAVE_NEON` | ARM NEON / AArch64 | 128 bits |
| `NUMC_HAVE_RVV` | RISC-V Vector | Scalable |

Priority: AVX-512 > AVX2 > SVE2 > SVE > NEON > RVV. Scalar fallback is always available.

### Intrinsic File Organization

ISA-specific kernels live in `src/intrinsics/`:

```
src/intrinsics/
  ├─ elemwise_avx2.h         # add/sub/mul fast kernels (AVX2)
  ├─ elemwise_avx512.h        # add/sub/mul fast kernels (AVX-512)
  ├─ elemwise_neon.h          # add/sub/mul fast kernels (NEON)
  ├─ elemwise_sve.h           # add/sub/mul fast kernels (SVE)
  ├─ elemwise_rvv.h           # add/sub/mul fast kernels (RVV)
  ├─ gemm_avx2.h              # packed GEMM micro-kernels (AVX2)
  ├─ gemm_avx512.h            # packed GEMM micro-kernels (AVX-512)
  ├─ reduce_avx2.h            # reduction kernels (AVX2)
  └─ ...
```

Each ISA file provides the same function signatures, so the dispatcher selects the right one at compile time.

## Matmul Three-Tier System

`numc_matmul()` selects from three implementations based on matrix size and ISA:

### Tier 1: GEMMSUP (Small Matrices)

For small matrices where packing overhead would dominate compute time:
- **AVX2 f32**: matrices up to ~96^3 FLOPs
- Unpacked SIMD -- operates directly on source arrays
- Avoids the cost of packing A and B into cache-blocked panels

### Tier 2: Packed GEMM (Primary Path)

For larger matrices, uses Goto's 5-loop algorithm:

```
for each NC-wide panel of B (loop 4: JC loop)
  Pack B panel into contiguous buffer
  for each MC-tall panel of A (loop 3: IC loop)
    Pack A panel into contiguous buffer
    for each micro-panel (loop 2: JR loop, loop 1: IR loop)
      Call micro-kernel: C[ir:ir+MR, jr:jr+NR] += A_packed * B_packed
```

- **Cache blocking**: MC (rows), KC (depth), NC (columns) panels sized to fit L1/L2/L3 cache.
- **Micro-kernels**: ISA-specific register-tiled inner loops. AVX2: 6x16 for f32, 6x8 for f64.
- **Parallelism**: 2D IC x JR OpenMP parallelism.
- Supports all 10 dtypes with per-type micro-kernels.

### Tier 3: Naive Fallback

Triple-loop C implementation for platforms without SIMD support.

## OpenMP Parallelization

numc only parallelizes when the work is large enough to offset thread overhead:

| Threshold | Value | Used For |
|-----------|-------|----------|
| `NUMC_OMP_BYTES_PER_THREAD` | 512 KB | Element-wise ops |
| `NUMC_OMP_REDUCE_BYTES_PER_THREAD` | 256 KB | Reductions (bandwidth-bound) |

Below these thresholds, operations use `#pragma omp simd` (vectorization only, no threading). This prevents slowdowns on small arrays where thread creation would take longer than the computation.

The macros `NUMC_OMP_FOR` and `NUMC_OMP_REDUCE_FOR` handle the threshold logic automatically.

## Type System: X-Macro Pattern

numc uses X-macros to generate per-type code without duplication. A single operation template is instantiated for all 10 types:

```c
// In kernel.h
#define KERNEL(DTYPE_ENUM, CTYPE)  \
  case DTYPE_ENUM: {               \
    CTYPE *a = ...; CTYPE *b = ...; CTYPE *o = ...;  \
    for (size_t i = 0; i < n; i++) o[i] = a[i] + b[i]; \
    break; }

switch (dtype) {
  GENERATE_NUMC_TYPES(KERNEL)  // Expands to 10 case blocks
}
#undef KERNEL
```

`GENERATE_NUMC_TYPES(MACRO)` stamps out `MACRO(NUMC_DTYPE_INT8, int8_t)`, `MACRO(NUMC_DTYPE_INT16, int16_t)`, etc. for all 10 types.

Variants exist for subsets: `GENERATE_FLOAT_NUMC_TYPES`, `GENERATE_INT_NUMC_TYPES`, `GENERATE_SIGNED_INT_NUMC_TYPES`, etc.

## Runtime Warm-Up

On program startup, a constructor function:
1. Sets `KMP_BLOCKTIME=200` (if not already set) to reduce Intel OpenMP thread wake-up latency.
2. Executes a dummy parallel region to pre-warm the OMP thread pool.

This avoids a ~50ms cold-start penalty on the first `numc_matmul` call.
