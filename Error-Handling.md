# Error Handling

`numc` provides a detailed error reporting mechanism through `NumcErrorCode` and a thread-local error object.

## `NumcErrorCode`

| Code | Name | Description |
| :--- | :--- | :--- |
| `0` | `NUMC_ERR_NONE` | No error occurred. |
| `-1` | `NUMC_ERR_NULL` | A `NULL` pointer was passed where not allowed. |
| `-2` | `NUMC_ERR_MALLOC` | A memory allocation failure occurred. |
| `-3` | `NUMC_ERR_SHAPE` | Shape or dimension mismatch between arrays. |
| `-4` | `NUMC_ERR_TYPE` | Data type mismatch or unsupported type. |
| `-5` | `NUMC_ERR_BOUNDS` | An index was out of bounds. |
| `-99` | `NUMC_ERR_INTERNAL` | An unspecified internal error occurred. |

## Error Reporting Functions

### `numc_get_error`
```c
NumcError numc_get_error(void);
```
Returns the last error that occurred on the calling thread. The `NumcError` struct contains the integer `code` and a string `msg`.

### `numc_log_error`
```c
void numc_log_error(const NumcError *err);
```
Logs the details of the error to `stderr`, including the message and context where it was set.

## Setting Errors (Internal)

The library uses the `NUMC_SET_ERROR` macro to set detailed errors including file and line information.

```c
NUMC_SET_ERROR(NUMC_ERR_SHAPE, "Shape mismatch: expected (%zu, %zu), got (%zu, %zu)", 
               expected_rows, expected_cols, actual_rows, actual_cols);
```
