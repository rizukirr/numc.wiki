# Broadcasting

Broadcasting allows binary operations to work on arrays with different shapes. numc follows the same broadcasting rules as NumPy.

## The Rules

When operating on two arrays, numc compares their shapes element-wise from the **trailing (rightmost) dimensions**:

1. If both dimensions are equal, they match.
2. If one dimension is `1`, it is broadcast (stretched) to match the other.
3. If dimensions differ and neither is `1`, the operation fails with `NUMC_ERR_SHAPE`.

If arrays have different numbers of dimensions, the smaller array is padded with `1`s on the left.

## Examples

### Same Shape (No Broadcasting)

```
(2, 3) + (2, 3) -> (2, 3)    // Element-wise, no broadcast needed
```

### Broadcast One Dimension

```
(1, 4) + (3, 4) -> (3, 4)    // Row [1,2,3,4] added to each of 3 rows
```

```c
size_t sa[] = {1, 4}, sb[] = {3, 4}, so[] = {3, 4};
NumcArray *a = numc_array_create(ctx, sa, 2, NUMC_DTYPE_FLOAT32, nullptr);
NumcArray *b = numc_array_create(ctx, sb, 2, NUMC_DTYPE_FLOAT32, nullptr);
NumcArray *out = numc_array_create(ctx, so, 2, NUMC_DTYPE_FLOAT32, nullptr);

float da[] = {1, 2, 3, 4};
float db[] = {10, 20, 30, 40,
              50, 60, 70, 80,
              90, 100, 110, 120};
numc_array_write(a, da);
numc_array_write(b, db);

numc_add(a, b, out);
// [[11, 22, 33, 44],
//  [51, 62, 73, 84],
//  [91, 102, 113, 124]]
```

### Both Dimensions Broadcast (Outer Product Style)

```
(3, 1) + (1, 4) -> (3, 4)
```

```c
size_t sa[] = {3, 1}, sb[] = {1, 4}, so[] = {3, 4};
NumcArray *a = numc_array_create(ctx, sa, 2, NUMC_DTYPE_FLOAT32, nullptr);
NumcArray *b = numc_array_create(ctx, sb, 2, NUMC_DTYPE_FLOAT32, nullptr);
NumcArray *out = numc_array_create(ctx, so, 2, NUMC_DTYPE_FLOAT32, nullptr);

float da[] = {1, 2, 3};
float db[] = {10, 20, 30, 40};
numc_array_write(a, da);
numc_array_write(b, db);

numc_add(a, b, out);
// [[11, 21, 31, 41],
//  [12, 22, 32, 42],
//  [13, 23, 33, 43]]
```

### Rank Mismatch (Left-Padding)

When arrays have different numbers of dimensions, the smaller one is treated as if padded with `1`s on the left:

```
   (4,) + (3, 4) -> (3, 4)
// Same as:
// (1, 4) + (3, 4) -> (3, 4)
```

```c
size_t sa[] = {4}, sb[] = {3, 4}, so[] = {3, 4};
NumcArray *a = numc_array_create(ctx, sa, 1, NUMC_DTYPE_FLOAT32, nullptr);
NumcArray *b = numc_array_create(ctx, sb, 2, NUMC_DTYPE_FLOAT32, nullptr);
NumcArray *out = numc_array_create(ctx, so, 2, NUMC_DTYPE_FLOAT32, nullptr);

float da[] = {1, 2, 3, 4};
float db[] = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
numc_array_write(a, da);
numc_array_write(b, db);

numc_add(a, b, out);
// Vector [1,2,3,4] added to each row of the 3x4 matrix
```

### Incompatible Shapes

```
(2, 3) + (3, 2) -> ERROR (NUMC_ERR_SHAPE)
// Trailing dimensions: 3 != 2, neither is 1
```

## Which Operations Support Broadcasting?

All binary element-wise operations support broadcasting:

- `numc_add`, `numc_sub`, `numc_mul`, `numc_div`
- `numc_pow`, `numc_fma`
- `numc_maximum`, `numc_minimum`
- `numc_eq`, `numc_gt`, `numc_lt`, `numc_ge`, `numc_le`
- `numc_where`

Scalar operations (`numc_add_scalar`, etc.) are effectively broadcasting a scalar across the entire array.

## Output Array Shape

You must pre-allocate the output array with the correct broadcast shape. The broadcast shape is computed by taking the element-wise maximum of each dimension:

```
(3, 1) op (1, 4) -> output must be (3, 4)
   (4,) op (3, 4) -> output must be (3, 4)
(2, 1, 3) op (4, 1) -> output must be (2, 4, 3)
```

## Performance Note

Broadcasting with contiguous arrays of the same shape takes the **fast path**: direct SIMD kernel with OpenMP parallelism. When shapes differ and broadcasting is needed, numc falls back to a generic N-dimensional walker, which is correct but slower. For best performance, prefer same-shape operations when possible.
