# miniexpr

miniexpr is an embeddable C library for evaluating typed kernels over array blocks.
Use `me_prepare_formula` for elementwise expressions such as `sqrt(x*x + y*y)`.
Use `me_prepare_menudet` for versioned [Menudet](doc/menudet-intro.md) functions
with local variables, conditionals, loops and block reductions.

Both entry points return an immutable `me_kernel`. Prepare once and evaluate
many blocks, including concurrent calls with separate output buffers.
The kernel API supports numeric types, fixed-width UCS-4 strings and bytes.
Windows builds require clang-cl.

**Migrating from 0.x?** The classic `me_compile` and `me_eval` families,
variable-length output and legacy DSL have been removed.
See the [C API migration table](doc/c-api-1.md) before rebuilding your application.

## Quick example

This [complete program](examples/01_formula_kernel.c) computes four values
and prints 12, 24, 36 and 48.

```c
#include "miniexpr_kernel.h"
#include <stdio.h>

int main(void) {
    double a[] = {1.0, 2.0, 3.0, 4.0};
    double b[] = {10.0, 20.0, 30.0, 40.0};
    double out[4] = {0};

    me_input_spec inputs[] = {{"a", ME_FLOAT64, 0}, {"b", ME_FLOAT64, 0}};
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = inputs;
    sig.ninputs = 2;

    me_kernel *kernel = NULL;
    me_error err = {0};
    if (me_prepare_formula("a * 2.0 + b", &sig, NULL, &kernel, &err) != ME_SUCCESS) {
        fprintf(stderr, "prepare failed: %s\n", err.message);
        return 1;
    }
    me_buffer bufs[] = {{a, sizeof(a)}, {b, sizeof(b)}};
    me_block block = ME_BLOCK_INITIALIZER;
    block.nitems = 4;
    if (me_eval_block(kernel, bufs, 2, (me_mut_buffer){out, sizeof(out)}, &block, NULL, &err) != ME_SUCCESS) {
        fprintf(stderr, "eval failed: %s\n", err.message);
        me_kernel_free(kernel);
        return 1;
    }
    for (int i = 0; i < 4; i++) {
        printf("out[%d] = %.1f\n", i, out[i]);
    }
    me_kernel_free(kernel);
    return 0;
}
```

The signature defines input order and types. Each buffer holds an address
and its capacity in **bytes**. The block length counts **elements**.
Use `me_describe` to query an inferred output type before allocating storage.
The caller owns the buffers and the `me_error` diagnostic.

## Menudet kernels

```python
def kernel(x, y):
    t = sin(x) ** 2
    if y > 0:
        return t + cos(y) ** 2
    return t
```

Pass the version (`"0.1"` or `"0.2"`) and source to `me_prepare_menudet`.
The [Menudet example](examples/02_menudet_kernel.c) shows how to prepare
and evaluate a function in C. For validation alone, use `me_validate_menudet`
or `me_validate_menudet_ex` from `miniexpr.h`.

| Preparation policy | Menudet behavior |
| --- | --- |
| `ME_EXEC_INTERPRET` (default) | Use the typed interpreter. |
| `ME_EXEC_AUTO` | Try direct SIMD for eligible single-return kernels. Prefer JIT for multi-statement kernels and explicit compiler pragmas. |
| `ME_EXEC_PREFER_JIT` | Try JIT and allow interpreter fallback. |
| `ME_EXEC_REQUIRE_JIT` | Reject preparation if JIT is unavailable. |

Formulas use the interpreter. For Menudet, the available acceleration paths
include direct SIMD, in-memory TinyCC and the system C compiler on POSIX.
Use `me_eval_block_backend` to see which backend ran a particular block.
See the [kernel programming guide](doc/dsl-usage.md) for JIT and math settings.

## Documentation

- [Getting started](doc/get-started.md) and [runnable C examples](examples/README.md)
- [Kernel preparation, execution and padded grids](doc/core-api.md)
- [Streaming reductions and scans](src/miniexpr_reduce.h)
- [Menudet 0.1](doc/dsl-spec/0.1.md) and [0.2 annotations](doc/dsl-spec/0.2.md)
- [NumPy arithmetic](doc/numpy-arithmetic-0.1.md) and [math functions](doc/numpy-functions-0.1.md)
- [Native host execution](doc/native-execution.md) and [graph contracts](doc/native-graphs-1.md)
- [Build options](README_DEVELOPERS.md) and [benchmarks](bench/README.md)

## Building

```bash
cmake -S . -B build -G Ninja
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## License

BSD 3-Clause License. See [LICENSE](LICENSE) for details.

### Third-party components
- **tinyexpr**: Zlib license (see [LICENSE-TINYEXPR](LICENSE-TINYEXPR)).
- **SLEEF**: Boost Software License 1.0 (see [LICENSE-SLEEF](LICENSE-SLEEF)).
- **libtcc (TinyCC)**: LGPL-2.1-or-later (see [LICENSE-LIBTCC](LICENSE-LIBTCC)).

Copyright (c) 2025-2026, The Blosc Development Team.
