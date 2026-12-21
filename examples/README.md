# C examples

Run these commands from the repository root with a single-configuration CMake generator.

```sh
cmake -S . -B build -DMINIEXPR_BUILD_EXAMPLES=ON
cmake --build build --parallel
./build/examples/01_formula_kernel
./build/examples/02_menudet_kernel
```

| Example | What it shows | Output values |
| --- | --- | --- |
| [01_formula_kernel.c](01_formula_kernel.c) | Prepare `a * 2.0 + b` once for two float64 input buffers. | 12, 24, 36, 48 |
| [02_menudet_kernel.c](02_menudet_kernel.c) | Prepare a Menudet function with a conditional and `ME_EXEC_AUTO`. | 1, 1, 2, 5 |

Both examples use byte capacities for the input and output buffers and release
the kernel after evaluation. See the [kernel API](../doc/core-api.md) for
captures, masks and coordinate context.
