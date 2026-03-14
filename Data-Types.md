# Data Types

numc supports 10 numeric types covering all common integer and floating-point widths. Every operation (arithmetic, reductions, matmul, random) works on all 10 types.

## NumcDType Enum

| Enum | C Type | Size | Description |
|------|--------|------|-------------|
| `NUMC_DTYPE_INT8` | `int8_t` | 1 byte | Signed 8-bit integer (-128 to 127) |
| `NUMC_DTYPE_INT16` | `int16_t` | 2 bytes | Signed 16-bit integer |
| `NUMC_DTYPE_INT32` | `int32_t` | 4 bytes | Signed 32-bit integer |
| `NUMC_DTYPE_INT64` | `int64_t` | 8 bytes | Signed 64-bit integer |
| `NUMC_DTYPE_UINT8` | `uint8_t` | 1 byte | Unsigned 8-bit integer (0 to 255) |
| `NUMC_DTYPE_UINT16` | `uint16_t` | 2 bytes | Unsigned 16-bit integer |
| `NUMC_DTYPE_UINT32` | `uint32_t` | 4 bytes | Unsigned 32-bit integer |
| `NUMC_DTYPE_UINT64` | `uint64_t` | 8 bytes | Unsigned 64-bit integer |
| `NUMC_DTYPE_FLOAT32` | `float` | 4 bytes | Single-precision IEEE 754 |
| `NUMC_DTYPE_FLOAT64` | `double` | 8 bytes | Double-precision IEEE 754 |

## Choosing a Type

| Use Case | Recommended Type | Why |
|----------|-----------------|-----|
| General-purpose math | `FLOAT32` | Good precision, fast SIMD (8 elements/register on AVX2) |
| High-precision computation | `FLOAT64` | Full double precision, 4 elements/register on AVX2 |
| Image data (pixels) | `UINT8` | Standard 0-255 pixel range |
| Neural network weights | `FLOAT32` | Standard for ML training |
| Index arrays / argmax output | `INT64` | Holds any valid index |
| Memory-constrained int data | `INT8` / `INT16` | Smallest footprint |
| Counters / IDs | `INT32` or `UINT32` | Good range for most applications |

## Type Constraints

- **Binary operations** (`numc_add`, `numc_mul`, etc.) require all arrays to have the **same dtype**. There is no implicit type promotion.
- **Scalar operations** (`numc_add_scalar`, etc.) accept a `double` scalar which is cast to the array's dtype before the operation.
- **Reductions** (`numc_sum`, `numc_mean`, etc.) accumulate in the array's own dtype. For integer types, this means integer arithmetic (truncation for mean).
- **Math functions** (`numc_exp`, `numc_log`, `numc_sqrt`) on integer types cast through float internally, then truncate back to the integer type.

```c
// This works: same dtype
NumcArray *a = numc_array_zeros(ctx, shape, 2, NUMC_DTYPE_FLOAT32);
NumcArray *b = numc_array_zeros(ctx, shape, 2, NUMC_DTYPE_FLOAT32);
NumcArray *out = numc_array_zeros(ctx, shape, 2, NUMC_DTYPE_FLOAT32);
numc_add(a, b, out);  // OK

// This fails: dtype mismatch
NumcArray *c = numc_array_zeros(ctx, shape, 2, NUMC_DTYPE_INT32);
numc_add(a, c, out);  // Returns NUMC_ERR_TYPE
```

## Helper Functions

### `numc_dtype_size`
```c
size_t numc_dtype_size(NumcDType dt);
```
Returns the size of one element in bytes. Example: `numc_dtype_size(NUMC_DTYPE_FLOAT32)` returns `4`.

### `numc_dtype_align`
```c
size_t numc_dtype_align(NumcDType dt);
```
Returns the alignment requirement of one element in bytes.

### `numc_dtype_is_float`
```c
bool numc_dtype_is_float(NumcDType dt);
```
Returns `true` for `FLOAT32` and `FLOAT64`.

### `numc_dtype_is_signed`
```c
bool numc_dtype_is_signed(NumcDType dt);
```
Returns `true` for all signed types (INT8/16/32/64 and FLOAT32/64). Returns `false` for UINT types.

## Integer Overflow Behavior

Integer operations in numc follow C's standard behavior:
- **Unsigned types** wrap around (modular arithmetic).
- **Signed types** overflow is undefined behavior in C, but numc uses two's complement arithmetic on all supported platforms.
- `numc_abs()` on `INT8_MIN` (-128) wraps back to -128 since 128 doesn't fit in `int8_t`.
