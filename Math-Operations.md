# Mathematical Operations

`numc` provides a wide range of mathematical functions that are optimized for performance using SIMD and OpenMP.

## Element-wise Operations

### Basic Arithmetic
Binary operations on two arrays of the same shape.

- **`numc_add(a, b, out)`**: `out = a + b`
- **`numc_sub(a, b, out)`**: `out = a - b`
- **`numc_mul(a, b, out)`**: `out = a * b`
- **`numc_div(a, b, out)`**: `out = a / b`
- **`numc_pow(a, b, out)`**: `out = a ^ b`
- **`numc_fma(a, b, c, out)`**: `out = a * b + c` (Fused Multiply-Add)

### Scalar Operations
Operations involving one array and a scalar `double`.

- **`numc_add_scalar(a, val, out)`**: `out = a + val`
- **`numc_sub_scalar(a, val, out)`**: `out = a - val`
- **`numc_mul_scalar(a, val, out)`**: `out = a * val`
- **`numc_div_scalar(a, val, out)`**: `out = a / val`

These functions also have **in-place** versions:
- `numc_add_scalar_inplace(a, val)`
- `numc_sub_scalar_inplace(a, val)`
- `numc_mul_scalar_inplace(a, val)`
- `numc_div_scalar_inplace(a, val)`

### Unary Operations
Unary operations that operate on a single input array.

- **`numc_neg(a, out)`**: `out = -a`
- **`numc_abs(a, out)`**: `out = |a|`
- **`numc_sqrt(a, out)`**: `out = sqrt(a)`
- **`numc_exp(a, out)`**: `out = exp(a)`
- **`numc_log(a, out)`**: `out = ln(a)`
- **`numc_clip(a, out, min, max)`**: `out = clip(a, min, max)`

Each unary operation (except `clip`) also has an in-place version (e.g., `numc_neg_inplace(a)`).

### Comparison Operations
Comparisons return an array of 0 or 1.

- **`numc_eq(a, b, out)`**: `out = a == b`
- **`numc_gt(a, b, out)`**: `out = a > b`
- **`numc_lt(a, b, out)`**: `out = a < b`
- **`numc_ge(a, b, out)`**: `out = a >= b`
- **`numc_le(a, b, out)`**: `out = a <= b`

Also available with scalar values (e.g., `numc_gt_scalar(a, val, out)`).

## Reductions

Reductions collapse one or more dimensions of an array.

- **`numc_sum(a, out)`**: Full array sum.
- **`numc_sum_axis(a, axis, keepdim, out)`**: Sum along the specified axis.
- **`numc_mean(a, out)`**: Full array mean.
- **`numc_mean_axis(a, axis, keepdim, out)`**: Mean along the specified axis.
- **`numc_max(a, out)`**: Full array maximum value.
- **`numc_max_axis(a, axis, keepdim, out)`**: Maximum value along an axis.
- **`numc_min(a, out)`**: Full array minimum value.
- **`numc_min_axis(a, axis, keepdim, out)`**: Minimum value along an axis.

## Search and Selection

- **`numc_argmax(a, out)`**: Index of the maximum element.
- **`numc_argmin(a, out)`**: Index of the minimum element.
- **`numc_where(cond, a, b, out)`**: `out[i] = cond[i] ? a[i] : b[i]`

## Linear Algebra

- **`numc_dot(a, b, out)`**: Multi-purpose dot product with NumPy semantics.
- **`numc_matmul(a, b, out)`**: High-performance matrix multiplication using SIMD kernels.
