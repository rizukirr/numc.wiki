# Shape Manipulation

numc provides operations to change array dimensions without copying data (zero-copy views) or with a fresh data layout.

## Reshape

### In-Place: `numc_array_reshape`

Changes the shape of an array without moving data. The total number of elements must stay the same.

```c
size_t shape[] = {2, 3};
NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
int32_t data[] = {1, 2, 3, 4, 5, 6};
numc_array_write(a, data);
// a is [[1, 2, 3], [4, 5, 6]]

size_t new_shape[] = {3, 2};
numc_array_reshape(a, new_shape, 2);
// a is now [[1, 2], [3, 4], [5, 6]]

size_t flat[] = {6};
numc_array_reshape(a, flat, 1);
// a is now [1, 2, 3, 4, 5, 6]
```

Returns `0` on success, or `NUMC_ERR_SHAPE` if the total element count changes.

> **Note:** In-place reshape only updates the metadata (shape and strides). No data is moved. The array must be contiguous for reshape to work correctly.

### Copy: `numc_array_reshape_copy`

Creates a new array with the desired shape, copying data into a fresh contiguous layout:

```c
NumcArray *flat = numc_array_reshape_copy(a, (size_t[]){6, 1}, 2);
// flat is a new array, shape (6, 1)
// original a is unchanged
```

## Transpose

### In-Place: `numc_array_transpose`

Swaps dimensions by reordering axes. This is a zero-copy view -- only metadata (strides) changes, no data is moved.

```c
size_t shape[] = {2, 3};
NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
int32_t data[] = {1, 2, 3, 4, 5, 6};
numc_array_write(a, data);
// a = [[1, 2, 3], [4, 5, 6]]

size_t axes[] = {1, 0};  // Swap axis 0 and axis 1
numc_array_transpose(a, axes);
// a is now shape (3, 2):
// [[1, 4], [2, 5], [3, 6]]
```

**Important:** After in-place transpose, the array is typically **non-contiguous**. The data buffer hasn't changed -- only the strides are reordered so that traversal follows the transposed layout.

```c
numc_array_is_contiguous(a);  // false after transpose
```

### Copy: `numc_array_transpose_copy`

Creates a new array with transposed layout and contiguous memory:

```c
NumcArray *t = numc_array_transpose_copy(a, (size_t[]){1, 0});
// t is a new contiguous array with transposed data
numc_array_is_contiguous(t);  // true
```

### Higher-Dimensional Transpose

For N-D arrays, `axes` specifies the new order of all dimensions:

```c
// 3D array, shape (2, 3, 4)
// Transpose to (4, 2, 3):
size_t axes[] = {2, 0, 1};
numc_array_transpose(a, axes);
```

## Slice

### `numc_array_slice` / `NUMC_SLICE`

Extracts a sub-range along one axis. Returns a **zero-copy view** -- the slice shares the original data buffer.

```c
size_t shape[] = {2, 3};
NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
int32_t data[] = {10, 20, 30, 40, 50, 60};
numc_array_write(a, data);
// a = [[10, 20, 30], [40, 50, 60]]

// Slice row 1 (axis=0, start=1, stop=2, step=1)
NumcArray *row = NUMC_SLICE(a, .axis = 0, .start = 1, .stop = 2, .step = 1);
// row = [[40, 50, 60]], shape (1, 3)
```

The `NUMC_SLICE` macro is a convenience wrapper around `numc_array_slice`. Slice parameters:

| Parameter | Description |
|-----------|-------------|
| `.axis` | Which dimension to slice along |
| `.start` | Start index (inclusive) |
| `.stop` | Stop index (exclusive) |
| `.step` | Step size (must be >= 1) |

Since slices are views, modifying the slice modifies the original:

```c
// Writing to the slice writes to the original array's data
float *ptr = (float *)numc_array_data(row);
ptr[0] = 999.0f;
// Original array is also modified at that position
```

## Contiguous Layout

### `numc_array_is_contiguous`

Check if an array's data is laid out contiguously in memory:

```c
bool c = numc_array_is_contiguous(a);
```

Freshly created arrays are always contiguous. Transpose and slice operations may produce non-contiguous arrays.

### `numc_array_contiguous`

Forces a non-contiguous array into a contiguous layout by copying data:

```c
// After transpose, array is non-contiguous
numc_array_transpose(a, (size_t[]){1, 0});
numc_array_is_contiguous(a);   // false

// Make it contiguous (re-lays out data in memory)
numc_array_contiguous(a);
numc_array_is_contiguous(a);   // true
```

## Why Contiguity Matters

- **SIMD fast path**: Element-wise operations on contiguous arrays use direct SIMD kernels with OpenMP parallelism. Non-contiguous arrays fall back to a generic N-dimensional walker.
- **Raw data access**: You can only safely index `numc_array_data()` as a flat array if the array is contiguous.
- **Matmul**: `numc_matmul` works on both layouts, but contiguous inputs enable the packed GEMM fast path.

If performance is critical and your array has been transposed or sliced, consider calling `numc_array_contiguous()` before heavy computation.

## Complete Example

```c
NumcCtx *ctx = numc_ctx_create();

// Create a 2x3 array
size_t shape[] = {2, 3};
NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
int32_t data[] = {1, 2, 3, 4, 5, 6};
numc_array_write(a, data);
numc_array_print(a);
// [[1, 2, 3], [4, 5, 6]]

// Reshape to 3x2
numc_array_reshape(a, (size_t[]){3, 2}, 2);
numc_array_print(a);
// [[1, 2], [3, 4], [5, 6]]

// Transpose to 2x3
numc_array_transpose(a, (size_t[]){1, 0});
numc_array_print(a);
// [[1, 3, 5], [2, 4, 6]]

// Make contiguous for fast operations
numc_array_contiguous(a);

// Slice first row
NumcArray *row = NUMC_SLICE(a, .axis = 0, .start = 0, .stop = 1, .step = 1);
numc_array_print(row);
// [[1, 3, 5]]

numc_ctx_free(ctx);
```
