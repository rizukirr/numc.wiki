# Array Creation and Properties

`NumcArray` is the primary N-dimensional tensor type in `numc`. It supports multiple data types, contiguous and non-contiguous layouts, and zero-copy geometry.

## Array Creation

### `numc_array_create`
```c
NumcArray *numc_array_create(NumcCtx *ctx, const size_t *shape, size_t dim, NumcDType dtype);
```
Creates an uninitialized array with the given shape and data type.

### `numc_array_zeros`
```c
NumcArray *numc_array_zeros(NumcCtx *ctx, const size_t *shape, size_t dim, NumcDType dtype);
```
Creates an array with all elements set to zero.

### `numc_array_fill`
```c
NumcArray *numc_array_fill(NumcCtx *ctx, const size_t *shape, size_t dim, NumcDType dtype, const void *value);
```
Creates an array with all elements set to a specific value.

### `numc_array_copy`
```c
NumcArray *numc_array_copy(const NumcArray *arr);
```
Deep-copy an array within the same context.

### `numc_array_write`
```c
void numc_array_write(NumcArray *arr, const void *data);
```
Copy raw bytes into the array's data buffer.

## Shape Manipulation

### `numc_array_reshape` (In-place)
```c
int numc_array_reshape(NumcArray *arr, const size_t *new_shape, size_t new_dim);
```
Reshapes the array in-place. Total element count must stay the same.

### `numc_array_transpose` (In-place)
```c
int numc_array_transpose(NumcArray *arr, const size_t *axes);
```
Swap dimensions of an array in-place. Axes is an array of dimension indices in the new order.

### `numc_array_slice` (View)
```c
NumcArray *numc_array_slice(const NumcArray *arr, NumcSlice *slice);
```
Returns a zero-copy view of the sliced array. Use the `NUMC_SLICE` macro for convenience.

## Properties

- **`numc_array_size(arr)`**: Total number of elements.
- **`numc_array_ndim(arr)`**: Number of dimensions.
- **`numc_array_dtype(arr)`**: Data type (`NumcDType`).
- **`numc_array_data(arr)`**: Raw pointer to the data buffer.
- **`numc_array_shape(arr, buffer)`**: Copies the shape into a buffer.
- **`numc_array_strides(arr, buffer)`**: Copies byte-strides into a buffer.
- **`numc_array_is_contiguous(arr)`**: Returns `true` if the layout is contiguous.

## Utilities

### `numc_array_print`
```c
void numc_array_print(const NumcArray *array);
```
Prints the contents of an array to `stdout`.
