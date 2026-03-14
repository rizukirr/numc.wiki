# Data Types

`numc` supports various numerical data types via the `NumcDType` enum.

## `NumcDType`

| Enum | C Type | Description |
| :--- | :--- | :--- |
| `NUMC_DTYPE_INT8` | `int8_t` | Signed 8-bit integer. |
| `NUMC_DTYPE_INT16` | `int16_t` | Signed 16-bit integer. |
| `NUMC_DTYPE_INT32` | `int32_t` | Signed 32-bit integer. |
| `NUMC_DTYPE_INT64` | `int64_t` | Signed 64-bit integer. |
| `NUMC_DTYPE_UINT8` | `uint8_t` | Unsigned 8-bit integer. |
| `NUMC_DTYPE_UINT16` | `uint16_t` | Unsigned 16-bit integer. |
| `NUMC_DTYPE_UINT32` | `uint32_t` | Unsigned 32-bit integer. |
| `NUMC_DTYPE_UINT64` | `uint64_t` | Unsigned 64-bit integer. |
| `NUMC_DTYPE_FLOAT32` | `float` | Single-precision floating point. |
| `NUMC_DTYPE_FLOAT64` | `double` | Double-precision floating point. |

## Type Helper Functions

- **`numc_dtype_size(dtype)`**: Returns the size of an element in bytes.
- **`numc_dtype_align(dtype)`**: Returns the alignment requirement of an element in bytes.
- **`numc_dtype_is_float(dtype)`**: Returns `true` for float types.
- **`numc_dtype_is_signed(dtype)`**: Returns `true` for signed types.

## Type Group Macros (Advanced)

`numc` provides macros to generate code for groups of types.

- `GENERATE_NUMC_TYPES(NUMC_DTYPE)`: Generate code for all 10 types.
- `GENERATE_INT_NUMC_TYPES(NUMC_DTYPE)`: Generate code for all integer types.
- `GENERATE_FLOAT_NUMC_TYPES(NUMC_DTYPE)`: Generate code for float types.
- `GENERATE_SIGNED_INT_NUMC_TYPES(NUMC_DTYPE)`: Generate code for signed integers.
- `GENERATE_UNSIGNED_INT_NUMC_TYPES(NUMC_DTYPE)`: Generate code for unsigned integers.
