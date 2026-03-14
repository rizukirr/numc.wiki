# Context and Lifecycle Management

`numc` uses an **arena allocator** (`NumcCtx`) to manage memory. This approach allows for O(1) allocation and zero fragmentation by freeing all memory in the arena at once.

## `NumcCtx` Functions

### `numc_ctx_create`
```c
NumcCtx *numc_ctx_create(void);
```
Creates a new context. All arrays allocated from this context are freed together via `numc_ctx_free()`.
Returns a pointer to the context, or `NULL` on failure.

### `numc_ctx_free`
```c
void numc_ctx_free(NumcCtx *ctx);
```
Frees the context and all arrays created from it. This function is `NULL`-safe.

## Checkpoints

`numc` allows for granular memory management within a context using checkpoints. This is useful for temporary calculations in loops.

### `numc_ctx_checkpoint`
```c
NumcCheckpoint numc_ctx_checkpoint(NumcCtx *ctx);
```
Saves the current allocation state of the context.

### `numc_ctx_restore`
```c
void numc_ctx_restore(NumcCtx *ctx, NumcCheckpoint checkpoint);
```
Restores the context to a previously saved checkpoint. All arrays allocated *after* the checkpoint are freed. Pointers to arrays created *before* the checkpoint remain valid.

### Example: Using Checkpoints in a Loop

```c
NumcCheckpoint cp = numc_ctx_checkpoint(ctx);

for (int i = 0; i < 100; i++) {
  // Temporary allocations for intermediate steps
  NumcArray *temp = numc_array_rand(ctx, shape, 2, NUMC_DTYPE_FLOAT32);
  
  // Do some calculations...
  
  // Free all temporary arrays allocated in this iteration
  numc_ctx_restore(ctx, cp);
}
```
