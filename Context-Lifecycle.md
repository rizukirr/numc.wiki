# Context and Lifecycle

Every `NumcArray` is owned by a `NumcCtx`. The context wraps a bump-pointer arena allocator -- a memory management strategy that makes allocation fast (O(1) bump) and deallocation instant (free the entire arena at once).

## Why Arenas?

Traditional `malloc`/`free` memory management has two problems for numerical computing:

1. **Fragmentation** -- frequent small allocations fragment the heap, slowing future allocations.
2. **Tracking** -- you must individually `free()` every array, which is error-prone and leads to leaks.

numc's arena approach solves both:

- **Fast allocation** -- allocating an array is just incrementing a pointer. No free-list search.
- **Zero fragmentation** -- memory is allocated linearly within blocks.
- **Bulk free** -- `numc_ctx_free()` releases all memory in one call. No tracking needed.
- **No leaks** -- if you free the context, nothing leaks. Period.

## Creating and Freeing a Context

```c
// Create a context
NumcCtx *ctx = numc_ctx_create();

// All arrays belong to this context
NumcArray *a = numc_array_create(ctx, (size_t[]){3, 3}, 2, NUMC_DTYPE_FLOAT32, nullptr);
NumcArray *b = numc_array_rand(ctx, (size_t[]){3, 3}, 2, NUMC_DTYPE_FLOAT32);
NumcArray *c = numc_array_create(ctx, (size_t[]){3, 3}, 2, NUMC_DTYPE_FLOAT32, nullptr);
numc_add(a, b, c);

// Free the context -- a, b, and c are all freed
numc_ctx_free(ctx);
// After this point, a, b, c are all invalid pointers
```

`numc_ctx_free()` is NULL-safe, so `numc_ctx_free(NULL)` is a no-op.

## Typical Usage Pattern

Most programs follow this structure:

```c
int main() {
  NumcCtx *ctx = numc_ctx_create();

  // ... create arrays, do computation ...

  numc_ctx_free(ctx);
  return 0;
}
```

For longer-running programs, you might use multiple contexts for different phases:

```c
void train_epoch(const float *data, size_t n) {
  // Each epoch gets its own context
  NumcCtx *ctx = numc_ctx_create();

  // All intermediate arrays are automatically cleaned up
  NumcArray *input = numc_array_create(ctx, ...);
  NumcArray *weights = numc_array_rand(ctx, ...);
  NumcArray *output = numc_array_create(ctx, ...);

  // ... training logic ...

  numc_ctx_free(ctx);  // All intermediates freed
}
```

## Checkpoints: Fine-Grained Memory Control

For loops with temporary allocations, use checkpoints to avoid unbounded memory growth:

```c
NumcCtx *ctx = numc_ctx_create();

// Persistent arrays -- allocated before the checkpoint
size_t shape[] = {100, 100};
NumcArray *weights = numc_array_rand(ctx, shape, 2, NUMC_DTYPE_FLOAT32);
NumcArray *result = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);

// Save checkpoint BEFORE the loop
NumcCheckpoint cp = numc_ctx_checkpoint(ctx);

for (int i = 0; i < 1000; i++) {
  // Temporary arrays for this iteration
  NumcArray *grad = numc_array_rand(ctx, shape, 2, NUMC_DTYPE_FLOAT32);
  NumcArray *temp = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);

  numc_mul(weights, grad, temp);
  numc_add(result, temp, result);

  // Restore checkpoint -- grad and temp are freed
  // weights and result (allocated before checkpoint) remain valid
  numc_ctx_restore(ctx, cp);
}

// weights and result are still valid here
numc_ctx_free(ctx);
```

Without checkpoints, this loop would allocate 2000 temporary arrays that remain in memory until `numc_ctx_free()`.

### How Checkpoints Work

A checkpoint records the current position of the arena's bump pointer. Restoring a checkpoint simply rewinds the pointer, making the memory available for reuse. Arrays allocated before the checkpoint are untouched.

```
Arena memory:
[weights][result]|checkpoint|[grad][temp]
                 ^                       ^
                 saved position          current position

After restore:
[weights][result]|checkpoint|
                 ^
                 pointer rewound here -- grad/temp memory is reusable
```

### Rules

- Arrays allocated **before** a checkpoint survive a restore.
- Arrays allocated **after** a checkpoint are invalidated by a restore.
- You can nest checkpoints, but they must be restored in reverse order.
- Never use a pointer to an array after restoring past it.

## API Reference

### `numc_ctx_create`
```c
NumcCtx *numc_ctx_create(void);
```
Creates a new context with an empty arena. Returns `NULL` on allocation failure.

### `numc_ctx_free`
```c
void numc_ctx_free(NumcCtx *ctx);
```
Frees the context and all arrays it owns. NULL-safe.

### `numc_ctx_checkpoint`
```c
NumcCheckpoint numc_ctx_checkpoint(NumcCtx *ctx);
```
Saves the current arena position. Returns a `NumcCheckpoint` value.

### `numc_ctx_restore`
```c
void numc_ctx_restore(NumcCtx *ctx, NumcCheckpoint checkpoint);
```
Restores the arena to a saved checkpoint. All arrays allocated after the checkpoint become invalid.
