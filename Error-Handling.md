# Error Handling

numc uses integer return codes and a thread-local error state for detailed diagnostics.

## Return Codes

All operations return `0` on success and a negative `NumcErrorCode` on failure:

```c
int err = numc_add(a, b, out);
if (err != 0) {
  // Something went wrong
}
```

## Error Codes

| Code | Constant | Description |
|------|----------|-------------|
| `0` | `NUMC_ERR_NONE` | Success |
| `-1` | `NUMC_ERR_NULL` | NULL pointer passed where not allowed |
| `-2` | `NUMC_ERR_MALLOC` | Memory allocation failed |
| `-3` | `NUMC_ERR_SHAPE` | Shape or dimension mismatch |
| `-4` | `NUMC_ERR_TYPE` | Dtype mismatch or unsupported type |
| `-5` | `NUMC_ERR_BOUNDS` | Index out of bounds |
| `-99` | `NUMC_ERR_INTERNAL` | Internal error (bug) |

## Checking Errors

### Simple Check

```c
int err = numc_matmul(a, b, out);
if (err) {
  fprintf(stderr, "matmul failed with code %d\n", err);
  numc_ctx_free(ctx);
  return 1;
}
```

### Detailed Error Information

Use `numc_get_error()` to retrieve the last error on the current thread:

```c
int err = numc_add(a, b, out);
if (err) {
  NumcError e = numc_get_error();
  fprintf(stderr, "Error %d: %s\n", e.code, e.msg);
}
```

The `NumcError` struct contains:
- `int code` -- the error code (same as the return value)
- `const char *msg` -- a human-readable message with context

### Logging Errors

`numc_log_error()` prints the error details to `stderr`:

```c
int err = numc_add(a, b, out);
if (err) {
  NumcError e = numc_get_error();
  numc_log_error(&e);
  // Prints something like: "Error -3: Shape mismatch: ..."
}
```

## Common Error Scenarios

### Shape Mismatch

```c
// Adding arrays with incompatible shapes
size_t s1[] = {2, 3}, s2[] = {3, 2};
NumcArray *a = numc_array_create(ctx, s1, 2, NUMC_DTYPE_INT32, nullptr);
NumcArray *b = numc_array_create(ctx, s2, 2, NUMC_DTYPE_INT32, nullptr);
NumcArray *out = numc_array_create(ctx, s1, 2, NUMC_DTYPE_INT32, nullptr);

int err = numc_add(a, b, out);
// err == NUMC_ERR_SHAPE (-3)
```

### Dtype Mismatch

```c
// Mixing float32 and int32
NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);
NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
NumcArray *out = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);

int err = numc_add(a, b, out);
// err == NUMC_ERR_TYPE (-4)
```

### NULL Pointer

```c
int err = numc_add(NULL, b, out);
// err == NUMC_ERR_NULL (-1)
```

### Reshape Mismatch

```c
// Reshaping to a different total element count
NumcArray *a = numc_array_create(ctx, (size_t[]){2, 3}, 2, NUMC_DTYPE_INT32, nullptr);
int err = numc_array_reshape(a, (size_t[]){2, 2}, 2);  // 6 != 4
// err == NUMC_ERR_SHAPE (-3)
```

## Thread Safety

The error state is **thread-local** -- each thread has its own last error. Calling `numc_get_error()` from one thread will not return errors set by another thread.

## Error Handling Pattern

A typical pattern for functions that chain multiple operations:

```c
int compute(NumcCtx *ctx) {
  NumcArray *a = numc_array_rand(ctx, (size_t[]){100, 100}, 2,
                                  NUMC_DTYPE_FLOAT32);
  NumcArray *b = numc_array_rand(ctx, (size_t[]){100, 100}, 2,
                                  NUMC_DTYPE_FLOAT32);
  NumcArray *out = numc_array_create(ctx, (size_t[]){100, 100}, 2,
                                      NUMC_DTYPE_FLOAT32, nullptr);

  if (!a || !b || !out) return NUMC_ERR_MALLOC;

  int err;
  if ((err = numc_add(a, b, out))) return err;
  if ((err = numc_mul_scalar_inplace(out, 0.5))) return err;
  if ((err = numc_exp_inplace(out))) return err;

  numc_array_print(out);
  return 0;
}
```

Since the context owns all arrays, you don't need to individually free them on error -- just free the context.
