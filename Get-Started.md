# Getting Started with numc

To start using **numc** in your C projects, follow these steps.

## Installation

### Prerequisites

- **CMake** 3.25 or higher.
- **C23** compliant compiler (GCC 13+, Clang 17+, or MSVC with `/std:c17` / `/std:clatest`).
- **OpenMP** (optional, but highly recommended for performance).

### Build from Source

```bash
git clone https://github.com/rizukirr/numc.git
cd numc
mkdir build && cd build
cmake ..
make -j$(nproc)
sudo make install
```

## Basic Usage

Include the `numc/numc.h` header in your source file and link against the `numc` library.

### Example: `main.c`

```c
#include <numc/numc.h>
#include <stdio.h>

int main() {
  NumcCtx *ctx = numc_ctx_create();

  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_rand(ctx, shape, 2, NUMC_DTYPE_FLOAT32);
  
  printf("Random 2x3 Array:\n");
  numc_array_print(a);

  numc_ctx_free(ctx);
  return 0;
}
```

### Compile

```bash
gcc main.c -lnumc -o demo
./demo
```

## Next Steps

- Explore [Array Creation and Properties](Array-Creation)
- Learn about [Mathematical Operations](Math-Operations)
- Understand [Context and Lifecycle Management](Context-Lifecycle)
