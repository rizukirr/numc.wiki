# Building and Linking

This page covers how to integrate numc into your own CMake projects.

## Option 1: `find_package` (Installed)

After installing numc system-wide (`cmake --install build`), use `find_package`:

```cmake
cmake_minimum_required(VERSION 3.25)
project(my_app LANGUAGES C)

find_package(numc REQUIRED)

add_executable(my_app main.c)
target_link_libraries(my_app PRIVATE numc::numc)
```

This automatically sets up include paths and links the library.

## Option 2: `FetchContent` (Download at Build Time)

No installation required. CMake downloads and builds numc as part of your project:

```cmake
cmake_minimum_required(VERSION 3.25)
project(my_app LANGUAGES C)

include(FetchContent)
FetchContent_Declare(
  numc
  GIT_REPOSITORY https://github.com/rizukirr/numc.git
  GIT_TAG        main
)
FetchContent_MakeAvailable(numc)

add_executable(my_app main.c)
target_link_libraries(my_app PRIVATE numc)
```

When used as a subdirectory, numc automatically disables tests, benchmarks, and examples.

## Option 3: `add_subdirectory` (Vendored)

Clone numc into your project tree (e.g., `third_party/numc`):

```cmake
cmake_minimum_required(VERSION 3.25)
project(my_app LANGUAGES C)

add_subdirectory(third_party/numc)

add_executable(my_app main.c)
target_link_libraries(my_app PRIVATE numc)
```

## Option 4: pkg-config

For non-CMake build systems, numc installs a `numc.pc` file:

```bash
# Makefile
CFLAGS  += $(shell pkg-config --cflags numc)
LDFLAGS += $(shell pkg-config --libs numc)
```

```bash
# Command line
gcc main.c $(pkg-config --cflags --libs numc) -o demo
```

## Compiler Selection

numc builds with GCC 14+, Clang 19+, or `clang-cl` on Windows. MSVC projects can include and link numc, but `cl.exe` cannot compile numc itself. To select a compiler:

```bash
# Use Clang
CC=clang cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

# Use GCC
CC=gcc cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

# Use clang-cl, from a Visual Studio developer prompt
cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=clang-cl -DCMAKE_BUILD_TYPE=Release
```

## Build Types

| Build Type | Flags | Use |
|------------|-------|-----|
| `Debug` | `-g -O0` | Development, debugging |
| `Release` | `-O3 -DNDEBUG` | Production, benchmarks |
| `RelWithDebInfo` | `-O2 -g` | Profiling |

With `NUMC_OPTIMIZE_NATIVE=ON` (default), Release builds add `-march=native` for best SIMD support on your hardware.

## OpenMP

numc automatically detects OpenMP. If available, operations on large arrays are parallelized. To disable:

```bash
cmake -S . -B build -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON
```

Without OpenMP, numc still uses SIMD but runs single-threaded.
