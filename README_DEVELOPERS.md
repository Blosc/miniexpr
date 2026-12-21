# Developer Notes

This document collects developer-facing build options, internal execution semantics, runtime JIT tuning knobs, and advanced numerical graph interfaces.

---

## Evaluation & API Semantics

Start with [the kernel and grid API](doc/core-api.md) and the
[C API migration guide](doc/c-api-1.md). Supply explicit input types and use
`ME_AUTO` to infer the output dtype. Set an exact byte width for each fixed-width
string or bytes input. Hosts own variable-length storage.

Use `me_grid_describe_block` to query live and padded item counts.
`me_grid_eval_block` gathers live lanes for partial blocks and zeroes output
padding. Menudet block reductions operate on the live group. Streaming hosts
can also call the helpers in [miniexpr_reduce.h](src/miniexpr_reduce.h).

## Building & CMake Options

### Core CMake Flags

| CMake Option | Default | Description |
| :--- | :--- | :--- |
| `-DMINIEXPR_BUILD_SHARED=ON\|OFF` | `ON` | Build shared library |
| `-DMINIEXPR_BUILD_STATIC=ON\|OFF` | `ON` | Build static library |
| `-DMINIEXPR_BUILD_TESTS=ON\|OFF` | `ON` | Build test suite |
| `-DMINIEXPR_BUILD_EXAMPLES=ON\|OFF` | `ON` | Build example programs |
| `-DMINIEXPR_BUILD_BENCH=ON\|OFF` | `ON` | Build benchmark executables |
| `-DMINIEXPR_USE_SLEEF=ON\|OFF` | `ON` | Fetch & enable SLEEF SIMD math acceleration |
| `-DMINIEXPR_USE_ACCELERATE=ON\|OFF` | `ON` | macOS Accelerate/vForce backend |
| `-DMINIEXPR_ENABLE_TCC_JIT=ON\|OFF` | `ON` | Enable in-memory TinyCC JIT backend |

### Build Invocations
- **Standard (CMake + Ninja)**:
  ```bash
  cmake -S . -B build -G Ninja
  cmake --build build -j
  ctest --test-dir build
  ```
- **Windows (`clang-cl`)**:
  CMake automatically selects the newest installed Visual Studio:
  ```bash
  cmake -S . -B build -T ClangCL
  cmake --build build
  ```
- **Run targeted tests**:
  ```bash
  ctest --test-dir build -R <pattern>
  ```

---

## Core Kernel, Grid, and Reduction APIs

For query engines and chunked storage frameworks (such as [C-Blosc2](https://github.com/Blosc/c-blosc2)), miniexpr provides zero-dependency core C headers ([`src/miniexpr_kernel.h`](src/miniexpr_kernel.h), [`src/miniexpr_grid.h`](src/miniexpr_grid.h), and [`src/miniexpr_reduce.h`](src/miniexpr_reduce.h)):

1. **Compiled Kernels**: Prepares and evaluates typed DSL and expression kernels (`me_prepare_menudet`, `me_eval_block`) without JSON or graph runtime dependencies.
2. **Grid Geometry**: Provides strided N-D block/chunk indexing helpers (`miniexpr_grid.h`).
3. **Shared Reductions**: Provides deterministic 8-way SIMD/unrolled reductions (`me_pairwise_sum_*`, `me_extrema_span`, `me_truth_span`, `me_moments_span`, `me_sum_span`, `me_prod_span`) with IEEE floating-point status preservation.

For full architectural details, see [doc/core-api.md](doc/core-api.md) and [doc/native-reductions.md](doc/native-reductions.md).

---

## JIT Runtime Internals & Tuning Knobs

### Execution Backends
- **Bundled TinyCC (`# me:compiler=tcc`)**: Compiles directly in memory with zero disk cache. On Linux, it uses anonymous `memfd`-backed RW/RX mappings.
- **System CC (`# me:compiler=cc`)**: Invokes an external compiler on POSIX to produce cached shared libraries in `TMPDIR`.
- **Call-Local Options**: Embedders can set `me_prepare_options.jit_options` to point to a `me_jit_options` structure to customize the compiler command, CFLAGS, cache directory, and tracing without modifying global environment variables.

### Internal Environment Variables (Debugging & Benchmarking)

| Variable | Values / Default | Description |
| :--- | :--- | :--- |
| `ME_SIMD_MATH_BACKEND` | `auto\|system\|sleef\|accelerate\|scalar` | Force math backend (`auto`/`system` select system math; `scalar` forces scalar) |
| `ME_DSL_JIT_COMPILER` | `tcc\|cc` | Override default JIT backend compiler |
| `ME_DSL_FP_MODE` | `strict\|contract\|fast` | Default floating-point contraction mode |
| `ME_DSL_WHILE_MAX_ITERS` | Integer | Override safety iteration cap for `while` loops |
| `ME_DSL_JIT_SIMD_FUSED` | `0\|1` (default `1`) | Enable direct SIMD lowering |
| `ME_DSL_JIT_POS_CACHE` | `0\|1` (default `1`) | Reuse compiled kernels in the POSIX process cache |
| `ME_DSL_JIT_DEBUG_CC` | `0\|1` (default `0`) | Print compiler output during runtime `cc` JIT builds |
| `ME_DSL_TRACE` | `0\|1` | Print compiler and JIT diagnostic traces to stderr |

---

## Contributing

Install pre-commit Git hooks after cloning:

```bash
./scripts/install-hooks.sh
```

Follow the K&R braces style, ensure all tests pass (`ctest --test-dir build`), and run `./check-whitespace.sh` before submitting changes.
