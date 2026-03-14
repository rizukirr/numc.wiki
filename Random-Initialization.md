# Random and Weight Initialization

`numc` features a fast thread-local pseudo-random number generator (PRNG) and common weight initialization techniques for machine learning.

## PRNG Seeding

### `numc_manual_seed`
```c
void numc_manual_seed(uint64_t seed);
```
Seeds the thread-local xoshiro256** PRNG. Call this before any random creation functions for reproducible results. If never called, a default fixed seed is used.

## Random Creation

### `numc_array_rand`
```c
NumcArray *numc_array_rand(NumcCtx *ctx, const size_t *shape, size_t dim, NumcDType dtype);
```
Creates an array filled with uniform random values.
- **Floating point**: Uniform distribution in the range `[0, 1)`.
- **Integer**: Full-range random bits masked to the type width.

### `numc_array_randn`
```c
NumcArray *numc_array_randn(NumcCtx *ctx, const size_t *shape, size_t dim, NumcDType dtype);
```
Creates an array filled with standard normal distribution `N(0, 1)` values using the Box-Muller transform.

## Neural Network Weight Initialization

### He (Kaiming) Initialization
```c
NumcArray *numc_array_random_he(NumcCtx *ctx, const size_t *shape, size_t dim, NumcDType dtype, size_t fan_in);
```
Recommended for layers followed by ReLU activations. Draws samples from `N(0, sqrt(2 / fan_in))`.

### Xavier (Glorot) Initialization
```c
NumcArray *numc_array_random_xavier(NumcCtx *ctx, const size_t *shape, size_t dim, NumcDType dtype, size_t fan_in, size_t fan_out);
```
Recommended for layers followed by tanh or sigmoid activations. Draws samples from a uniform distribution `[-limit, limit)`, where `limit = sqrt(6 / (fan_in + fan_out))`.
